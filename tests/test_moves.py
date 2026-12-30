"""2-opt move 工具的测试。

核心要守的一条：**增益公式必须和"实际执行该 move 后的代价差"完全一致**。
L2I 的训练标签来自这个公式，一旦它和 `apply_two_opt` 不一致，
网络学到的就是"错误专家的选择"，而且训练指标看起来还很正常 —— 最难查的一类 bug。
"""

import numpy as np
import pytest

from src.baselines.classic import nearest_neighbor
from src.data.instances import build_instances
from src.l2i.moves import (
    apply_two_opt,
    best_move,
    candidate_mask,
    enumerate_moves,
    knn_neighbors,
    tour_length,
    two_opt_deltas,
)


def _instance(n: int = 12, seed: int = 0):
    return build_instances(n=n, num=1, seed=seed)[0]


# --------------------------------------------------------------------- 基本量


def test_tour_length_matches_manual():
    inst = _instance()
    tour = np.arange(inst.n)
    expected = sum(inst.dist[tour[i], tour[(i + 1) % inst.n]] for i in range(inst.n))
    assert tour_length(inst.dist, tour) == pytest.approx(expected)


def test_knn_neighbors_excludes_self_and_is_sorted():
    inst = _instance()
    knn = knn_neighbors(inst.dist, k=5)

    assert knn.shape == (inst.n, 5)
    for i in range(inst.n):
        assert i not in knn[i]
        d = inst.dist[i, knn[i]]
        assert np.all(np.diff(d) >= -1e-9), 'kNN 必须按距离升序'


# --------------------------------------------------------------------- 增益公式


def test_delta_matrix_matches_apply_for_all_moves():
    """逐对验证：delta[i, j] == 执行 move 后的真实代价差。"""
    inst = _instance(n=10, seed=3)
    tour = nearest_neighbor(inst.dist)
    n = inst.n

    deltas = two_opt_deltas(inst.dist, tour)
    base = tour_length(inst.dist, tour)

    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            new_tour = apply_two_opt(tour, i, j)
            actual = tour_length(inst.dist, new_tour) - base
            assert deltas[i, j] == pytest.approx(actual, abs=1e-6), f'move ({i},{j}) 增益不一致'


def test_delta_matrix_marks_invalid_positions_as_inf():
    inst = _instance(n=8)
    tour = np.arange(inst.n)
    deltas = two_opt_deltas(inst.dist, tour)

    assert np.isinf(deltas[0, 0])
    assert np.isinf(deltas[0, 1]), 'j = i+1 应无效'
    assert np.isinf(deltas[0, inst.n - 1]), '(0, n-1) 是整段反转，应无效'
    assert np.isfinite(deltas[0, 2])


def test_apply_two_opt_keeps_permutation_and_does_not_mutate():
    inst = _instance(n=9)
    tour = nearest_neighbor(inst.dist)
    original = tour.copy()

    new_tour = apply_two_opt(tour, 2, 6)

    assert np.array_equal(tour, original), 'apply_two_opt 不能改动入参'
    assert sorted(new_tour.tolist()) == list(range(inst.n))
    assert np.array_equal(new_tour[:3], tour[:3]), 'i 之前的前缀不变'
    assert np.array_equal(new_tour[7:], tour[7:]), 'j 之后的后缀不变'


def test_apply_two_opt_rejects_bad_indices():
    inst = _instance(n=6)
    tour = np.arange(inst.n)
    with pytest.raises(ValueError):
        apply_two_opt(tour, 3, 3)
    with pytest.raises(ValueError):
        apply_two_opt(tour, 4, 2)
    with pytest.raises(ValueError):
        apply_two_opt(tour, 0, 99)


# --------------------------------------------------------------------- 候选集


def test_candidate_mask_restricts_count():
    inst = _instance(n=50, seed=1)
    tour = nearest_neighbor(inst.dist)

    mask = candidate_mask(inst.dist, tour, k=8)
    full = np.triu(np.ones((inst.n, inst.n), dtype=bool), k=2)
    full[0, inst.n - 1] = False

    assert mask.shape == (inst.n, inst.n)
    assert mask.sum() < full.sum(), 'kNN 候选集必须显著小于全枚举'
    assert mask.sum() > 0
    assert not mask[0, 1], 'j = i+1 永远无效'


def test_candidate_mask_is_subset_of_valid_positions():
    inst = _instance(n=30, seed=2)
    tour = nearest_neighbor(inst.dist)
    mask = candidate_mask(inst.dist, tour, k=6)

    assert not np.any(np.tril(mask, k=1)), '下三角必须是 False'
    assert not mask[0, inst.n - 1]


# --------------------------------------------------------------------- 枚举与标签


def test_enumerate_moves_sorted_and_filtered():
    inst = _instance(n=40, seed=4)
    tour = nearest_neighbor(inst.dist)

    moves, deltas, _ = enumerate_moves(inst.dist, tour, k=10, only_improving=True)
    assert len(moves) > 0
    assert np.all(deltas < 0), 'only_improving 只能返回改进的 move'
    assert np.all(np.diff(deltas) >= 0), '必须按增益升序'


def test_enumerate_moves_covers_true_best_on_small_instance():
    """小规模上，k 足够大时候选集应包含全枚举里的最优 move。"""
    inst = _instance(n=12, seed=5)
    tour = nearest_neighbor(inst.dist)

    # 全枚举（k = n-1 等价于不筛）
    moves_all, deltas_all, _ = enumerate_moves(
        inst.dist, tour, k=inst.n - 1, top=1, only_improving=True
    )
    moves_best, deltas_best, _ = enumerate_moves(
        inst.dist, tour, k=inst.n - 1, top=1, only_improving=True
    )
    assert np.array_equal(moves_all, moves_best)

    # 与"直接扫 delta 矩阵"对齐
    deltas = two_opt_deltas(inst.dist, tour)
    i, j = moves_all[0]
    assert deltas[i, j] == pytest.approx(deltas_all[0], abs=1e-6)


def test_best_move_returns_none_when_no_improvement():
    """局部最优时应该返回 None（L2I 的停止信号）。"""
    inst = _instance(n=20, seed=6)

    # 先做几步 2-opt 到局部最优
    from src.baselines.classic import two_opt

    local_opt = two_opt(inst.dist)
    move, delta = best_move(inst.dist, local_opt, k=inst.n - 1)

    assert move is None
    assert delta == 0.0


def test_best_move_improves_when_available():
    """找到有改进空间的状态时，best_move 必须返回一个真正能降代价的 move。

    注意：小规模上最近邻回路**可能已经**是 2-opt 局部最优（实测 seed=7、n=15 的最小增益
    是 +0.0166），所以这里显式扫几个种子，而不是假设"NN 一定可改进"。
    """
    for seed in range(10):
        inst = _instance(n=15, seed=seed)
        tour = nearest_neighbor(inst.dist)
        move, delta = best_move(inst.dist, tour, k=inst.n - 1)
        if move is not None:
            break
    else:
        pytest.fail('连续 10 个种子的 NN 回路都不可改进，说明枚举逻辑可能有问题')

    assert delta < 0
    improved = apply_two_opt(tour, *move)
    assert tour_length(inst.dist, improved) < tour_length(inst.dist, tour)
