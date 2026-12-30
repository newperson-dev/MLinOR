"""基线求解器的测试。

关键约束：
    1. 所有方法返回的必须是合法排列（``TSPInstance.check_tour`` 会校验）；
    2. 2-opt 不能比它的初始解更差；
    3. CP-SAT 与 LKH 在 n=8 上必须等于暴力枚举 —— 它们是 gap 的分母，错一位数就全盘皆错。
"""

import itertools

import numpy as np
import pytest

from src.baselines.classic import (
    BASELINES,
    greedy_insertion,
    nearest_neighbor,
    random_tour,
    solve_baseline,
    two_opt,
)
from src.baselines.solvers import cp_sat_solve, lkh_solve
from src.data.distance import EuclideanProvider, TSPInstance, TSPLIBEUC2DProvider


# --------------------------------------------------------------------- 夹具


def _square() -> TSPInstance:
    """单位正方形四个顶点。欧氏下的最优回路是周长 4.0。"""
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    return TSPInstance(dist=EuclideanProvider().build(pts), coords=pts, name='square')


def _int_instance(n: int, seed: int) -> TSPInstance:
    pts = np.random.default_rng(seed).integers(0, 100, size=(n, 2)).astype(np.float64)
    return TSPInstance(dist=TSPLIBEUC2DProvider().build(pts), name=f'int-n{n}')


def _brute_force_opt(dist) -> float:
    n = len(dist)
    best = None
    for perm in itertools.permutations(range(1, n)):
        tour = (0,) + perm
        cost = sum(dist[tour[i]][tour[(i + 1) % n]] for i in range(n))
        if best is None or cost < best:
            best = cost
    return float(best)


# --------------------------------------------------------------------- 合法性


@pytest.mark.parametrize('name', sorted(BASELINES))
def test_baselines_return_valid_permutation(name):
    inst = _int_instance(12, seed=0)
    tour = solve_baseline(name, inst.dist, seed=0)

    inst.check_tour(tour)          # 不合法会抛 ValueError
    assert inst.tour_cost(tour) > 0


def test_random_tour_is_reproducible():
    inst = _int_instance(10, seed=1)
    a = random_tour(inst.dist, np.random.default_rng(7))
    b = random_tour(inst.dist, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_unknown_baseline_raises():
    with pytest.raises(KeyError):
        solve_baseline('not_a_method', _int_instance(5, seed=0).dist)


# --------------------------------------------------------------------- 质量关系


def test_two_opt_never_worse_than_its_start():
    inst = _int_instance(25, seed=2)

    nn_cost = inst.tour_cost(nearest_neighbor(inst.dist))
    opt_cost = inst.tour_cost(two_opt(inst.dist))

    assert opt_cost <= nn_cost + 1e-9, f'2-opt({opt_cost}) 比最近邻({nn_cost}) 还差'


def test_two_opt_beats_random_tour():
    inst = _int_instance(30, seed=3)

    rand_cost = inst.tour_cost(random_tour(inst.dist, np.random.default_rng(0)))
    opt_cost = inst.tour_cost(two_opt(inst.dist))

    assert opt_cost < rand_cost


def test_two_opt_finds_square_optimum():
    inst = _square()
    tour = two_opt(inst.dist)
    assert inst.tour_cost(tour) == pytest.approx(4.0)


def test_nearest_neighbor_from_different_starts():
    """多起点是后面 POMO 的思路，这里确认基线支持换起点。"""
    inst = _int_instance(15, seed=4)
    costs = [
        inst.tour_cost(nearest_neighbor(inst.dist, start=s)) for s in (0, 3, 7)
    ]
    assert all(c > 0 for c in costs)
    inst.check_tour(nearest_neighbor(inst.dist, start=3))


def test_greedy_insertion_valid_and_better_than_random():
    inst = _int_instance(20, seed=5)
    greedy_cost = inst.tour_cost(greedy_insertion(inst.dist))
    rand_cost = inst.tour_cost(random_tour(inst.dist, np.random.default_rng(0)))
    assert greedy_cost < rand_cost


# --------------------------------------------------------------------- 参照解


def test_cp_sat_matches_brute_force():
    inst = _int_instance(8, seed=6)
    brute = _brute_force_opt(inst.dist)
    tour = cp_sat_solve(inst.dist)

    inst.check_tour(tour)
    assert inst.tour_cost(tour) == pytest.approx(brute)


def test_lkh_matches_brute_force():
    inst = _int_instance(8, seed=7)
    brute = _brute_force_opt(inst.dist)
    tour = lkh_solve(inst.dist)

    inst.check_tour(tour)
    assert inst.tour_cost(tour) == pytest.approx(brute)


def test_cp_sat_and_lkh_agree_on_medium_instance():
    """:n=14 上两种独立实现应给出同一个最优值。"""
    inst = _int_instance(14, seed=8)
    cp_cost = inst.tour_cost(cp_sat_solve(inst.dist))
    lkh_cost = inst.tour_cost(lkh_solve(inst.dist))
    assert cp_cost == pytest.approx(lkh_cost)


def test_solvers_reject_inf_matrix():
    mat = np.array([[0.0, 1.0], [np.inf, 0.0]])
    with pytest.raises(ValueError):
        cp_sat_solve(mat)
    with pytest.raises(ValueError):
        lkh_solve(mat)


def test_two_opt_on_asymmetric_matrix_still_valid():
    """非对称矩阵下 2-opt 不保证改进，但必须返回合法排列、不能崩。"""
    from src.data.distance import ExplicitMatrixProvider

    mat = np.array(
        [
            [0.0, 1.0, 9.0, 9.0],
            [2.0, 0.0, 1.0, 9.0],
            [9.0, 2.0, 0.0, 1.0],
            [1.0, 9.0, 2.0, 0.0],
        ]
    )
    inst = TSPInstance(dist=ExplicitMatrixProvider(mat).build())
    tour = two_opt(inst.dist)
    inst.check_tour(tour)
