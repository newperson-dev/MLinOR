"""D4 实例增强的测试（CPU，几毫秒）。

POMO 的实例增强依赖一个事实：**正方形上的 8 个对称变换是等距映射**，
所以变换坐标之后两两距离不变 —— 这正是"不用重算 dist"的前提。
一旦这里写错（比如把变换写成非等距的），增强就会悄悄改变问题本身，数字全废。
"""

import numpy as np
import pytest
import torch

from src.l2c.pomo import d4_coords


def _pairwise(coords: np.ndarray) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


def test_transforms_preserve_distances():
    """8 个变体的两两距离必须和原图完全一致。"""
    torch.manual_seed(0)
    coords = torch.rand(4, 12, 2)
    variants = d4_coords(coords)

    assert variants.shape == (4 * 8, 12, 2)

    base = coords.numpy()
    for i in range(4):
        ref = _pairwise(base[i])
        for k in range(8):
            got = _pairwise(variants[i * 8 + k].numpy())
            assert np.allclose(got, ref, atol=1e-5), f'实例 {i} 的第 {k} 个变体改变了距离'


def test_transforms_stay_in_unit_square():
    torch.manual_seed(1)
    coords = torch.rand(2, 10, 2)
    variants = d4_coords(coords)

    assert float(variants.min()) >= -1e-6
    assert float(variants.max()) <= 1 + 1e-6


def test_eight_variants_are_distinct():
    """8 个变体不能重复，否则"增强 8 倍"其实是自欺欺人。"""
    torch.manual_seed(2)
    coords = torch.rand(1, 15, 2)
    variants = d4_coords(coords).numpy()

    seen = []
    for v in variants:
        for prev in seen:
            assert not np.allclose(v, prev, atol=1e-6), '出现重复的对称变体'
        seen.append(v)
    assert len(seen) == 8


def test_first_variant_is_identity():
    torch.manual_seed(3)
    coords = torch.rand(1, 8, 2)
    assert torch.allclose(d4_coords(coords)[0], coords[0])


def test_rejects_non_2d_coords():
    with pytest.raises(ValueError):
        d4_coords(torch.rand(2, 5, 3))
