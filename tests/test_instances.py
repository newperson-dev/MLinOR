"""实例生成的测试：确定性、形状、分布、缓存、以及"矩阵类 provider 不该走生成器"。"""

import numpy as np
import pytest

from src.data.instances import (
    DISTRIBUTIONS,
    build_batch,
    build_instances,
    load_instances,
    make_eval_set,
    save_instances,
    stack_coords,
    stack_dist,
    to_torch,
)


def test_same_seed_same_instances():
    a = build_instances(n=8, num=3, seed=7)
    b = build_instances(n=8, num=3, seed=7)

    assert len(a) == len(b) == 3
    for x, y in zip(a, b):
        assert np.array_equal(x.dist, y.dist)
        assert np.array_equal(x.coords, y.coords)


def test_different_seed_different_instances():
    a = build_instances(n=8, num=1, seed=7)
    b = build_instances(n=8, num=1, seed=8)
    assert not np.array_equal(a[0].dist, b[0].dist)


def test_shapes_and_value_ranges():
    insts = build_instances(n=10, num=2, seed=1)

    for inst in insts:
        assert inst.n == 10
        assert inst.dist.shape == (10, 10)
        assert np.allclose(np.diag(inst.dist), 0.0)
        assert inst.coords.shape == (10, 2)
        assert 0.0 <= inst.coords.min() and inst.coords.max() <= 1.0


def test_integer_coords_option():
    insts = build_instances(n=12, num=2, seed=3, integer=True, span=100)

    coords = insts[0].coords
    assert np.allclose(coords, np.rint(coords)), 'integer=True 时坐标必须是整数'
    assert coords.min() >= 0 and coords.max() <= 99


def test_tsplib_provider_gives_integer_matrix():
    """整数坐标 + TSPLIB 口径 ⇒ 距离全整数（交叉验证的前提）。"""
    insts = build_instances(
        {'name': 'tsplib_euc_2d'}, n=12, num=1, seed=3, integer=True, span=100
    )
    d = insts[0].dist
    assert np.allclose(d, np.rint(d))
    assert d[d > 0].min() >= 1


def test_all_distributions_work():
    for name in DISTRIBUTIONS:
        insts = build_instances(n=8, num=2, seed=5, distribution=name)
        assert len(insts) == 2
        for inst in insts:
            assert inst.dist.shape == (8, 8)
            assert inst.coords.shape == (8, 2)
            assert np.isfinite(inst.dist).all()


def test_distribution_kwargs_passthrough():
    """gen_params 要能透传到分布生成器（这里给 cluster 指定簇数与方差）。"""
    insts = build_instances(
        n=20, num=1, seed=4, distribution='cluster', clusters=2, std=0.01
    )
    assert insts[0].dist.shape == (20, 20)


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        build_instances(n=1, num=1)
    with pytest.raises(ValueError):
        build_instances(n=5, num=0)
    with pytest.raises(KeyError, match='未知分布'):
        build_instances(n=5, num=1, distribution='not_a_distribution')


def test_matrix_provider_rejected_by_generator():
    """explicit/road 类 provider 不需要坐标，走生成器是用法错误，应明确报错。"""
    with pytest.raises(ValueError, match='不需要坐标'):
        build_instances(
            {'name': 'explicit', 'params': {'matrix': np.eye(3)}}, n=3, num=1
        )


# --------------------------------------------------------------------- 批与栈


def test_build_batch_shapes_and_dtype():
    coords, dist = build_batch(n=7, batch=3, seed=2)

    assert coords.shape == (3, 7, 2)
    assert dist.shape == (3, 7, 7)
    assert coords.dtype == np.float32
    assert dist.dtype == np.float32


def test_stack_helpers():
    insts = build_instances(n=6, num=4, seed=9)

    coords = stack_coords(insts)
    dist = stack_dist(insts)
    assert coords.shape == (4, 6, 2)
    assert dist.shape == (4, 6, 6)
    assert np.array_equal(dist[2], insts[2].dist)


def test_stack_coords_rejects_matrix_only_instances():
    from src.data.distance import TSPInstance

    inst = TSPInstance(dist=np.zeros((3, 3)) + 1.0)  # 没有 coords
    with pytest.raises(ValueError):
        stack_coords([inst])


# --------------------------------------------------------------------- 缓存


def test_cache_roundtrip(tmp_path):
    path = tmp_path / 'eval.npz'

    first = make_eval_set(n=6, num=4, seed=11, cache_path=path)
    assert path.is_file()

    second = make_eval_set(n=6, num=4, seed=11, cache_path=path)
    assert len(second) == 4
    assert np.allclose(stack_dist(first), stack_dist(second))
    assert np.allclose(stack_coords(first), stack_coords(second))
    assert first[0].name == second[0].name


def test_save_load_instances(tmp_path):
    insts = build_instances(n=5, num=3, seed=13)
    path = save_instances(insts, tmp_path / 'sub' / 'set.npz')   # 顺带测自动建目录
    loaded = load_instances(path)

    assert len(loaded) == 3
    for a, b in zip(insts, loaded):
        assert np.allclose(a.dist, b.dist)
        assert np.allclose(a.coords, b.coords)
        assert a.name == b.name


# --------------------------------------------------------------------- torch


def test_to_torch_shapes():
    import torch

    coords, dist = build_batch(n=5, batch=2, seed=1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    coords_t, dist_t = to_torch(coords, dist, device=device)

    assert coords_t.shape == (2, 5, 2)
    assert dist_t.shape == (2, 5, 5)
    assert coords_t.dtype == torch.float32
    assert str(dist_t.device).startswith(device)


# --------------------------------------------------------------------- 与"尺子"口径一致


def test_uniform_instance_on_unit_square_matches_expected_scale():
    """单位正方形上 n 个随机点的最优回路长度约 0.7124*sqrt(n)（BHH 定理）。

    这里只做量级检查：用来发现"坐标范围写错"这类愚蠢 bug（例如生成到 [0,100)）。
    """
    insts = build_instances(n=100, num=5, seed=21)
    costs = [inst.tour_cost(np.arange(inst.n)) for inst in insts]  # 随便一条回路当量级参考

    # 随机回路的期望长度远大于 BHH 值，这里只验证在同一数量级
    assert all(1.0 < c < 200.0 for c in costs), costs
