"""GRPO post-training trainer: Pretrain -> SFT -> GRPO 管线的第三阶段。"""

import torch
import torch.nn.functional as F
import tqdm

from ..basic.rl_loss import grpo_loss
from .seq_trainer import SeqTrainer


class GRPOSeqTrainer(SeqTrainer):
    """只在最后位置做 GRPO：一个用户 = 一条 prompt，{真实目标} ∪ 负例池 = G 个候选组。

    复用父类的负例采样（in-batch / q / logQ）、fit 主循环、早停、evaluate/predict、
    trainable checkpoint；唯一重写的是 train_one_epoch（把监督目标换成 RL 目标）。

    Args:
        ref_model (HLLMModel): 冻结的 SFT checkpoint 副本，作为 KL(π_θ‖π_ref) 锚点。
            必须是与 policy 独立的第二份模型实例，绝不能共享模块（否则 KL 恒为 0）。
        grpo_epochs (int): 每次 rollout 的内更新次数。=1 时 ρ≡1、PPO clip 退化；
            >=2 时第二次更新起 ρ≠1，信任域才真正生效（GRPO 论文即多次内更新）。
        beta (float): KL 系数。太小→策略漂移/崩坏，太大→学不动。
        clip_eps (float): PPO 裁剪半径。
        reward (str): 'shaped'（1 命中 + λ·cos(负例,目标) 稠密）| 'hit'（二值）|
            'rank'（正例按组内策略分数名次的倒数）。
        lambda_sim (float): shaped reward 中语义相似度项系数。
    """

    def __init__(self, *args, ref_model=None, grpo_epochs=2, beta=0.05, clip_eps=0.2,
                 reward='shaped', lambda_sim=0.5, **kwargs):
        super().__init__(*args, **kwargs)  # loss_type 需为 sampled_softmax：借用 q_table/in_batch_neg/q_sample 管线
        if ref_model is None:
            raise ValueError("GRPO 需要冻结的参考模型 ref_model（SFT checkpoint）")
        if reward not in ('shaped', 'hit', 'rank'):
            raise ValueError("reward 必须是 shaped/hit/rank")
        self.ref_model = ref_model.to(self.device).eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)  # KL 锚点绝不能被优化
        self.grpo_epochs = int(grpo_epochs)
        self.beta = float(beta)
        self.clip_eps = float(clip_eps)
        self.reward = reward
        self.lambda_sim = float(lambda_sim)
        self.last_metrics = {}

    @torch.no_grad()
    def _rollout(self, seq_tokens, time_diffs, targets):
        """一次 rollout：组构造 + π_old + π_ref + reward + 组内标准化优势，全部在此冻结。

        Returns:
            group_ids [B,G], old_logp/ref_logp [B,G], adv [B,G], valid [B,G] bool,
            logq [P], clash [B,P]（供内更新复现同一候选集/掩码）
        """
        rows = torch.arange(seq_tokens.size(0), device=self.device)
        last = self._last_positions(seq_tokens)
        # 当前策略
        q_states = self.model.encode(seq_tokens, time_diffs)[rows, last]        # 每用户的决策点表征 [B, D]（选最后一个位置的向量）
        # 冻结的 SFT，KL 的锚点
        ref_states = self.ref_model.encode(seq_tokens, time_diffs)[rows, last]
        cand, logq = self._sample_negatives(targets)                            # 共享负例池（M3 采样器）批大小为 15
        # 组 = 第 0 列真实目标 + 第 1..P 列负例；logQ 修正使组上 softmax 是全目录分布的一致性估计
        logits = self.model.score_items(q_states, cand)                         # [B, 15]
        ref_logits = self.ref_model.score_items(ref_states, cand)
        clash = targets.unsqueeze(1).eq(cand.unsqueeze(0))                      # 负例撞上本人目标 = 假负例，剔除
        logits = logits.masked_fill(clash, torch.finfo(logits.dtype).min) # [B, 15]
        ref_logits = ref_logits.masked_fill(clash, torch.finfo(ref_logits.dtype).min) # [B, 15]
        logits, ref_logits = logits - logq.unsqueeze(0), ref_logits - logq.unsqueeze(0)
        group_ids = torch.cat([targets.unsqueeze(1), cand.expand(targets.size(0), -1)], dim=1)  # 正样本和负样本 id 拼起来 [B, 16]
        pos = self.model.score_items(q_states, targets, paired=True)            # [B] 正列原始分（正例不做 logQ 修正）
        ref_pos = self.ref_model.score_items(ref_states, targets, paired=True)
        old_logp = F.log_softmax(torch.cat([pos.unsqueeze(1), logits], dim=1).float(), dim=-1) # 当前策略对组内样本的概率 [B, G]
        ref_logp = F.log_softmax(torch.cat([ref_pos.unsqueeze(1), ref_logits], dim=1).float(), dim=-1) # SFT 对组内样本的概率 [B, G]

        # ---- reward：三种形状（消融维度） ----
        rewards = torch.zeros_like(old_logp)
        rewards[:, 0] = 1.0                                                     # 命中
        if self.reward == 'rank':
            order = old_logp.argsort(dim=1, descending=True).argsort(dim=1)     # 正例在组内 rollout 策略下的名次
            rewards[:, 0] = 1.0 / (order[:, 0].float() + 1.0)
        elif self.reward == 'shaped':                                           # 稠密：负例按与目标的冻结语义相似度得部分奖励
            sim = self.model.get_item_embeddings(targets) @ self.model.get_item_embeddings(cand).t()
            rewards[:, 1:] = self.lambda_sim * sim

        # ---- 组内标准化优势：GRPO 用组均值当基线，砍掉 PPO 的 critic ----
        valid = torch.isfinite(old_logp) # [B, G]
        cnt = valid.sum(dim=1, keepdim=True).clamp_min(1)
        r = rewards * valid # 有效的 rewards
        mean = r.sum(dim=1, keepdim=True) / cnt
        var = (((rewards - mean) ** 2) * valid).sum(dim=1, keepdim=True) / cnt
        adv = (rewards - mean) / (var.sqrt() + 1e-4) * valid # 组内标准化优势 # [B, G]
        return group_ids, old_logp, ref_logp, adv, valid, logq, clash

    def train_one_epoch(self, data_loader, epoch, log_interval=10):
        """RL 训练轮：rollout（无梯度，冻结 reward/π_old/π_ref）→ grpo_epochs 次带梯度内更新。

        注：本重写不做梯度累积（accumulation_steps 在此不生效），直接调大 batch_size。
        """
        self.model.train()
        epoch_loss, batch_count = 0.0, 0
        tk0 = tqdm.tqdm(data_loader, desc="grpo", smoothing=0, mininterval=1.0)
        for i, (seq_tokens, _seq_positions, seq_time_diffs, targets) in enumerate(tk0):
            seq_tokens = seq_tokens.to(self.device)
            seq_time_diffs = seq_time_diffs.to(self.device)
            targets = targets.to(self.device).reshape(-1)

            # π_old/ref
            group_ids, old_logp, ref_logp, adv, valid, logq, clash = self._rollout(seq_tokens, seq_time_diffs, targets)
            rows = torch.arange(seq_tokens.size(0), device=self.device)
            last = self._last_positions(seq_tokens)

            for _ in range(self.grpo_epochs):
                with torch.autocast(device_type=self.device.type, enabled=self.amp):
                    q_states = self.model.encode(seq_tokens, seq_time_diffs)[rows, last] # [B, D]
                    raw = self.model.score_items(q_states, group_ids, paired=True).float()  # [B, G]
                    # 第 1.. 列补上与 rollout 同一套 logQ 修正与假负例 mask，
                    # 保证 π_θ 与 π_old/ref 在完全相同的候选集与偏置下归一化（ρ 才有意义）
                    pool = raw[:, 1:] - logq.unsqueeze(0)
                    pool = pool.masked_fill(clash, torch.finfo(raw.dtype).min)
                    # π_θ
                    policy_logp = F.log_softmax(torch.cat([raw[:, :1], pool], dim=1), dim=-1)
                    loss, metrics = grpo_loss(policy_logp, ref_logp, old_logp, adv, valid,
                                              beta=self.beta, clip_eps=self.clip_eps)
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                if self.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                epoch_loss += loss.item()
                self.last_metrics = metrics
            batch_count += 1
            if (i + 1) % log_interval == 0:
                tk0.set_postfix(kl=round(self.last_metrics.get('kl', 0), 4),
                                clip=round(self.last_metrics.get('clip', 0), 3))
        return epoch_loss / max(1, batch_count * self.grpo_epochs)
