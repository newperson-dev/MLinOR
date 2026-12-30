"""L2I 的损失函数：单标签交叉熵 vs listwise 软标签。

为什么需要软标签：实测（n=100、3000 状态）单标签 CE 会让网络塌陷到多数类 ——
训练日志里"与贪心选择相同"从 73.9% 涨到 **99.8%**，而"命中前瞻专家"卡在 **73.5%**。
也就是说网络学会了"照抄当前增益最大的那个"，只把 0.1% 的差异留给真正的学习。

根因是标签分布：大多数状态里，前瞻专家选的恰好就是贪心选的那个。单标签 CE 只奖励
"猜中第一名"，对"第二名其实只差 0.001"毫无区分。用**前瞻代价的 softmax** 当目标分布，
就能把"接近第一"和"离谱地差"区分开：``p_k ∝ exp(-(c_k - c_min) / (span · tau))``。
"""

from __future__ import annotations

import numpy as np
import torch


def soft_targets(costs: np.ndarray, tau: float = 0.1) -> np.ndarray:
    """把一个状态内各候选的"前瞻最终代价"变成概率分布。

    Args:
        costs: ``(m,)`` 每个候选执行并前瞻若干步后的最终回路代价。
        tau: 温度。越小越接近 one-hot；``tau -> 0`` 退化为单标签。

    Returns:
        ``(m,)`` 非负且和为 1；代价最低的候选权重最大。
    """
    c = np.asarray(costs, dtype=np.float64).ravel()
    if c.size == 0:
        return c

    span = float(c.max() - c.min())
    if span <= 1e-12:                     # 所有候选结果一样，退化成均匀分布
        return np.full_like(c, 1.0 / c.size)

    z = -(c - c.min()) / (span * max(float(tau), 1e-9))
    z -= z.max()
    p = np.exp(z)
    return p / p.sum()


def padded_soft_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """软标签交叉熵：``-(targets * log_softmax(logits)).sum(dim=1).mean()``。

    ``logits`` / ``targets`` 形状都是 ``(B, L)``，被 pad 的位置 target 为 0、
    logits 填一个很大的负数（如 ``-1e4``）。用 0 乘掉，所以不影响损失；
    不要用 ``-inf``，否则 ``0 * -inf = nan``。
    """
    logp = torch.log_softmax(logits, dim=1)
    return -(targets * logp).sum(dim=1).mean()


def accuracy_top1(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """每个状态的 top-1 命中数。"""
    return (logits.argmax(dim=1) == labels).sum()
