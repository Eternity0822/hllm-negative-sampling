"""GRPO 损失：PPO-clip 替代目标 + k3 估计的 KL 惩罚（GRPO 论文形式）。

与全目录策略配合使用：logp 来自 full-vocab log_softmax 的 gather，
不再依赖 16 槽组内 softmax。
"""

import torch


def grpo_loss(policy_logp, ref_logp, old_logp, adv, valid, beta=0.5, clip_eps=0.2):
    """组相对策略优化损失（全目录版）。

    Args:
        policy_logp (Tensor): [B, G] 当前策略在全目录 softmax 下对采样动作的 log 概率（带梯度）。
        ref_logp (Tensor): [B, G] 冻结 SFT 参考模型的全目录 log 概率。
        old_logp (Tensor): [B, G] rollout 时策略快照的全目录 log 概率。
        adv (Tensor): [B, G] 组内标准化后的优势 (r - mean) / (std + eps)。
        valid (Tensor): [B, G] bool。
        beta (float): KL(π_θ‖π_ref) 系数。
        clip_eps (float): PPO 裁剪半径 ε。

    公式:
        ρ_i = exp(logπ_θ - logπ_old)
        L   = -E[ min(ρ_i·A_i, clip(ρ_i, 1±ε)·A_i) ] + β·KL_k3(π_θ‖π_ref)
        KL_k3 = exp(d) - d - 1,  d = logπ_ref - logπ_θ（无偏低方差 KL 估计量）

    Returns:
        (loss, metrics): metrics 含 kl / clip（触发率）/ ratio（均值）/ hit_rate。
    """
    # 无效槽位保护（理论上全目录采样不会触发，保留兜底）
    old_logp = torch.where(valid, old_logp, policy_logp.detach())
    ref_logp = torch.where(valid, ref_logp, policy_logp.detach())

    ratio = torch.exp(policy_logp - old_logp)
    surr = torch.min(ratio * adv,
                     torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv) * valid
    diff = ref_logp - policy_logp
    kl = (torch.exp(diff) - diff - 1.0) * valid
    denom = valid.sum().clamp_min(1)
    loss = -surr.sum() / denom + beta * kl.sum() / denom

    # 监控指标
    hit_mask = (adv > 2.0) & valid  # 正优势极大 → 大概率是命中的动作（reward=1 且 std 小）
    metrics = {
        'kl': (kl.sum() / denom).item(),
        'clip': (((ratio - 1).abs() > clip_eps) & valid).float().sum().item() / denom.item(),
        'ratio': ratio[valid].mean().item() if bool(valid.any()) else 1.0,
        'hit_rate': hit_mask.float().sum().item() / denom.item(),
    }
    return loss, metrics
