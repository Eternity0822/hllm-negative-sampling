"""GRPO post-training trainer: Pretrain -> SFT -> GRPO 管线的第三阶段。

根本修复：策略定义在全目录 softmax 上，组 = 从 π_θ 自身采样的 G 个动作，
reward 因策略而异 → 优势有信息量，KL 锚同刻度。
"""

import torch
import torch.nn.functional as F
import tqdm

from ..basic.rl_loss import grpo_loss
from .seq_trainer import SeqTrainer


class GRPOSeqTrainer(SeqTrainer):
    """全目录 GRPO：策略 = softmax(score_items(states)) over V items，
    组 = 从 π_θ 采样 G 个动作，reward 反映采样是否命中目标。

    与原 16 槽组内 softmax 的核心区别：
    1. π_θ 定义在全目录（V=3953）上，与评估同刻度；
    2. 组内动作从策略自身采样（真实探索），reward 因用户/模型而异；
    3. KL 在全目录 softmax 上计算，锚定 SFT 全局排序几何。

    Args:
        ref_model (HLLMModel): 冻结的 SFT checkpoint 副本，KL 锚点。
        grpo_epochs (int): 每次 rollout 的内更新次数 (>=2 时 PPO-clip 生效)。
        beta (float): KL 系数。建议 0.3~1.0 以匹配优势尺度。
        clip_eps (float): PPO 裁剪半径。
        reward (str): 'hit'（采样命中=1）| 'shaped'（1 命中 + λ·cos 稠密）。
        lambda_sim (float): shaped reward 中非命中样本的语义相似度系数。
    """

    def __init__(self, *args, ref_model=None, grpo_epochs=2, beta=0.5, clip_eps=0.2,
                 reward='shaped', lambda_sim=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        if ref_model is None:
            raise ValueError("GRPO 需要冻结的参考模型 ref_model（SFT checkpoint）")
        if reward not in ('shaped', 'hit'):
            raise ValueError("reward 必须是 shaped 或 hit")
        self.ref_model = ref_model.to(self.device).eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)
        self.grpo_epochs = int(grpo_epochs)
        self.beta = float(beta)
        self.clip_eps = float(clip_eps)
        self.reward = reward
        self.lambda_sim = float(lambda_sim)
        self.last_metrics = {}

    def _full_log_softmax(self, states):
        """全目录 log_softmax(logits)，排除 PAD(id=0)。

        Returns: [B, V] log π_θ(·|user)
        """
        logits = self.model.score_items(states)  # [B, V]
        logits = logits.float()
        logits[:, 0] = torch.finfo(logits.dtype).min  # 排除 PAD
        return F.log_softmax(logits, dim=-1)

    @torch.no_grad()
    def _full_log_softmax_ref(self, states):
        """冻结参考模型的全目录 log_softmax。"""
        logits = self.ref_model.score_items(states)  # [B, V]
        logits = logits.float()
        logits[:, 0] = torch.finfo(logits.dtype).min
        return F.log_softmax(logits, dim=-1)

    @torch.no_grad()
    def _rollout(self, seq_tokens, time_diffs, targets, group_size):
        """全目录 rollout：从 π_θ 采样 G 个动作，计算 reward + 组内标准化优势。

        Returns:
            sampled_ids: [B, G] 从策略采样的物品 id
            old_logp:    [B, G] rollout 策略下这些 id 的 log π_old
            ref_logp:    [B, G] 冻结参考模型下这些 id 的 log π_ref
            adv:         [B, G] 组内标准化优势
            valid:       [B, G] bool（全为 True，采样自策略的动作天然有效）
        """
        rows = torch.arange(seq_tokens.size(0), device=self.device)
        last = self._last_positions(seq_tokens)

        # 编码
        q_states = self.model.encode(seq_tokens, time_diffs)[rows, last]       # [B, D]
        ref_states = self.ref_model.encode(seq_tokens, time_diffs)[rows, last] # [B, D]

        # 全目录 log 概率（同评估刻度）
        old_full_logp = self._full_log_softmax(q_states)           # [B, V]
        ref_full_logp = self._full_log_softmax_ref(ref_states)     # [B, V]

        # 从 π_θ 采样 G 个动作（真实探索！）
        probs = old_full_logp.exp()  # [B, V]
        # 数值安全：clamp + renormalize 防止采样时 NaN
        probs = probs.clamp_min(1e-10)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        # multinomial: 按 probs 的值进行随机采样，返回选中的 id
        sampled_ids = torch.multinomial(probs, num_samples=group_size, replacement=True)  # [B, G]

        # old_logp / ref_logp：采样动作在全目录分布下的 log 概率
        old_logp = old_full_logp.gather(dim=1, index=sampled_ids)  # [B, G]
        ref_logp = ref_full_logp.gather(dim=1, index=sampled_ids)  # [B, G]

        # ---- reward：因策略采样而异，有真实方差 ----
        hit = sampled_ids.eq(targets.unsqueeze(1)).float()  # [B, G] 命中=1
        rewards = hit.clone()

        if self.reward == 'shaped':
            # 非命中的采样动作按与目标的语义相似度给部分奖励
            with torch.no_grad():
                target_embs = self.model.get_item_embeddings(targets)          # [B, D]
                sampled_embs = self.model.get_item_embeddings(sampled_ids)     # [B, G, D]
                # cosine similarity（已 L2 归一化）
                sim = (target_embs.unsqueeze(1) * sampled_embs).sum(dim=-1)   # [B, G]
            # 命中的保持 1.0，未命中的加 λ·max(0, cos_sim)
            shaped = self.lambda_sim * sim.clamp(min=0)
            rewards = torch.where(hit > 0, torch.ones_like(hit), shaped)

        # ---- 组内标准化优势 ----
        # 采样自策略，所有动作都有效
        valid = torch.ones_like(rewards, dtype=torch.bool)  # [B, G]
        mean = rewards.mean(dim=1, keepdim=True)            # [B, 1]
        std = rewards.std(dim=1, keepdim=True).clamp_min(1e-4)  # [B, 1]
        adv = (rewards - mean) / std                        # [B, G]

        return sampled_ids, old_logp, ref_logp, adv, valid

    def train_one_epoch(self, data_loader, epoch, log_interval=10):
        """RL 训练轮：全目录 rollout → grpo_epochs 次带梯度内更新。"""
        self.model.train()
        epoch_loss, batch_count = 0.0, 0
        group_size = self.num_negatives  # G = 从 π_θ 采样的动作数（由 loss_params['num_negatives'] 传入）
        tk0 = tqdm.tqdm(data_loader, desc="grpo-full", smoothing=0, mininterval=1.0)
        for i, (seq_tokens, _seq_positions, seq_time_diffs, targets) in enumerate(tk0):
            seq_tokens = seq_tokens.to(self.device)
            seq_time_diffs = seq_time_diffs.to(self.device)
            targets = targets.to(self.device).reshape(-1)

            # rollout：冻结 π_old / π_ref / reward / adv
            sampled_ids, old_logp, ref_logp, adv, valid = self._rollout(
                seq_tokens, seq_time_diffs, targets, group_size
            )
            rows = torch.arange(seq_tokens.size(0), device=self.device)
            last = self._last_positions(seq_tokens)

            for _ in range(self.grpo_epochs):
                with torch.autocast(device_type=self.device.type, enabled=self.amp):
                    # 当前策略（带梯度）
                    q_states = self.model.encode(seq_tokens, seq_time_diffs)[rows, last]  # [B, D]
                    # 全目录 log_softmax → gather 采样动作
                    policy_full_logp = self._full_log_softmax(q_states)   # [B, V]
                    policy_logp = policy_full_logp.gather(1, sampled_ids) # [B, G]

                    loss, metrics = grpo_loss(
                        policy_logp, ref_logp, old_logp, adv, valid,
                        beta=self.beta, clip_eps=self.clip_eps
                    )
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
                                clip=round(self.last_metrics.get('clip', 0), 3),
                                hit=round(self.last_metrics.get('hit_rate', 0), 3))
        return epoch_loss / max(1, batch_count * self.grpo_epochs)
