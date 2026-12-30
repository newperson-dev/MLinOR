"""L2I 损失的测试（纯 numpy/torch，CPU，毫秒级）。

要守住的几个性质：

1. 软标签必须是概率分布，且"代价最低的候选"权重最大；
2. 温度越小越尖锐，``tau -> 0`` 时应接近 one-hot；
3. 所有候选结果相同时退化成均匀分布（不能除零）；
4. 被 pad 的位置不能影响损失（这是 ``0 * -1e4`` 而不是 ``0 * -inf`` 的原因）。
"""

import numpy as np
import pytest
import torch

from src.l2i.losses import padded_soft_ce, soft_targets


def test_soft_targets_is_distribution_and_peaks_at_min():
    costs = np.array([8.20, 8.10, 8.15, 8.40])
    p = soft_targets(costs, tau=0.1)

    assert p.shape == (4,)
    assert p.sum() == pytest.approx(1.0)
    assert np.all(p >= 0)
    assert int(np.argmax(p)) == 1, '代价最低的候选应有最大权重'
    assert int(np.argmin(p)) == 3, '代价最高的候选应有最小权重'


def test_temperature_controls_sharpness():
    costs = np.array([8.0, 8.1, 8.2])
    sharp = soft_targets(costs, tau=0.01)
    smooth = soft_targets(costs, tau=1.0)

    assert sharp[0] > smooth[0]
    # 极低温 → 近似 one-hot
    assert soft_targets(costs, tau=1e-6)[0] > 0.99


def test_uniform_when_all_candidates_equal():
    p = soft_targets(np.array([5.0, 5.0, 5.0]))
    assert np.allclose(p, [1 / 3, 1 / 3, 1 / 3])


def test_single_candidate():
    p = soft_targets(np.array([7.0]))
    assert p.tolist() == [1.0]


def test_padded_soft_ce_ignores_padding():
    """两个 batch 的 pad 长度不同，只要有效部分相同，损失就必须一样。"""
    logits_a = torch.tensor([[1.0, 2.0, -1e4]])
    logits_b = torch.tensor([[1.0, 2.0, -1e4, -1e4, -1e4]])
    targets_a = torch.tensor([[0.2, 0.8, 0.0]])
    targets_b = torch.tensor([[0.2, 0.8, 0.0, 0.0, 0.0]])

    loss_a = padded_soft_ce(logits_a, targets_a)
    loss_b = padded_soft_ce(logits_b, targets_b)

    assert torch.isfinite(loss_a) and torch.isfinite(loss_b)
    assert loss_a.item() == pytest.approx(loss_b.item(), abs=1e-6)


def test_padded_soft_ce_prefers_matching_scores():
    targets = torch.tensor([[0.8, 0.2]])
    good = padded_soft_ce(torch.tensor([[3.0, 0.0]]), targets)
    bad = padded_soft_ce(torch.tensor([[0.0, 3.0]]), targets)

    assert good < bad, '打分与目标一致时损失应更低'


def test_padded_soft_ce_equals_ce_for_one_hot():
    """tau→0 的软标签退化为 one-hot 时，数值应与交叉熵一致。"""
    logits = torch.tensor([[1.0, 2.5, -1e4]])
    one_hot = torch.tensor([[0.0, 1.0, 0.0]])

    soft = padded_soft_ce(logits, one_hot)
    ce = torch.nn.functional.cross_entropy(logits, torch.tensor([1]))

    assert soft.item() == pytest.approx(ce.item(), abs=1e-6)
