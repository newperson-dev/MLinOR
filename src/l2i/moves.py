"""2-opt 的候选 move 生成、增益计算与应用。

**这是 L2I 的地基**：神经网络的训练标签（每一步"哪个 move 最能改进"）就来自这里的
``enumerate_moves``，所以这里的增益公式必须和经典 2-opt 完全一致，否则标签是错的、
网络学到的是错的东西。`tests/test_moves.py` 会把它和暴力枚举对齐。

记号：tour 是 0..n-1 的排列，边按循环计（``t[i] → t[(i+1) % n]``）。
一个 2-opt move 由两条边 ``(i, i+1)`` 与 ``(j, j+1)`` 决定，把 ``t[i+1..j]`` 整段反转，
代价变化为::

    delta(i, j) = d[t_i, t_j] + d[t_{i+1}, t_{j+1}]
                  - d[t_i, t_{i+1}] - d[t_j, t_{j+1}]

``delta < 0`` 表示变好。只考虑 ``j >= i+2``；``(i, j) = (0, n-1)`` 是整段反转，恒等于原解，
必须排除。
"""

from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray


def tour_length(dist: ArrayLike, tour: ArrayLike) -> float:
    """闭合回路长度（只查 dist）。"""
    tour = np.asarray(tour, dtype=np.int64)
    return float(dist[tour, np.roll(tour, -1)].sum())


def knn_neighbors(dist: ArrayLike, k: int = 10) -> np.ndarray:
    """每个节点的 k 个最近邻，返回 ``(n, k)`` 的下标数组（不含自己）。

    候选 move 的筛选依据：2-opt 只有在"新边足够短"时才可能改进，
    所以经典实现都只看 kNN 边（LKH 也是这么做的）。
    """
    dist = np.asarray(dist, dtype=np.float64)
    n = len(dist)
    k = min(int(k), n - 1)

    order = np.argsort(dist, axis=1, kind='stable')
    neighbors = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        row = order[i]
        row = row[row != i]
        neighbors[i] = row[:k]
    return neighbors


def candidate_mask(dist: ArrayLike, tour: ArrayLike, k: int = 10) -> np.ndarray:
    """``(n, n)`` 布尔矩阵：位置对 ``(i, j)`` 是否值得尝试。

    条件（任一满足，都是经典 2-opt 候选集的做法）：

    * 新边 ``(t_i, t_j)`` 是 kNN 边；
    * 新边 ``(t_{i+1}, t_{j+1})`` 是 kNN 边。

    另外只保留 ``j >= i + 2``，并排除 ``(0, n-1)``（整段反转等于原解）。
    """
    dist = np.asarray(dist, dtype=np.float64)
    tour = np.asarray(tour, dtype=np.int64)
    n = len(tour)

    knn = knn_neighbors(dist, k)
    is_knn = np.zeros((n, n), dtype=bool)
    is_knn[np.repeat(np.arange(n), knn.shape[1]), knn.ravel()] = True

    t = tour
    t_next = np.roll(t, -1)

    head = is_knn[np.ix_(t, t)]              # (t_i, t_j) 是 kNN 边
    tail = is_knn[np.ix_(t_next, t_next)]    # (t_{i+1}, t_{j+1}) 是 kNN 边

    mask = np.triu(np.ones((n, n), dtype=bool), k=2)
    mask[0, n - 1] = False
    return mask & (head | tail)


def two_opt_deltas(dist: ArrayLike, tour: ArrayLike) -> np.ndarray:
    """所有 ``(i, j)`` 的 2-opt 增量矩阵 ``(n, n)``；无效位置填 ``+inf``。"""
    dist = np.asarray(dist, dtype=np.float64)
    tour = np.asarray(tour, dtype=np.int64)
    n = len(tour)

    t = tour
    t_next = np.roll(t, -1)

    d_ij = dist[np.ix_(t, t)]
    d_next_next = dist[np.ix_(t_next, t_next)]
    edge = dist[t, t_next]

    delta = d_ij + d_next_next - edge[:, None] - edge[None, :]

    valid = np.triu(np.ones((n, n), dtype=bool), k=2)
    valid[0, n - 1] = False
    return np.where(valid, delta, np.inf)


def enumerate_moves(
    dist: ArrayLike,
    tour: ArrayLike,
    k: int = 10,
    top: int | None = None,
    only_improving: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """列出候选 2-opt move，按增益升序（最改进的在前）。

    Args:
        dist: 距离矩阵。
        tour: 当前回路。
        k: kNN 候选边数量。
        top: 只返回前 ``top`` 个；``None`` 表示全部候选。
        only_improving: 只要 ``delta < 0`` 的 move。

    Returns:
        ``(moves, deltas, mask)``：``moves`` 形状 ``(m, 2)``；``deltas`` 对应增益；
        ``mask`` 是完整候选矩阵（网络逐边打分时也用得上）。
    """
    dist = np.asarray(dist, dtype=np.float64)
    tour = np.asarray(tour, dtype=np.int64)

    mask = candidate_mask(dist, tour, k)
    deltas = two_opt_deltas(dist, tour)

    flat = np.flatnonzero(mask.ravel())
    cand_delta = deltas.ravel()[flat]

    if only_improving:
        keep = cand_delta < 0
        flat, cand_delta = flat[keep], cand_delta[keep]

    order = np.argsort(cand_delta, kind='stable')
    flat, cand_delta = flat[order], cand_delta[order]

    if top is not None:
        flat, cand_delta = flat[: int(top)], cand_delta[: int(top)]

    n = len(tour)
    moves = np.stack([flat // n, flat % n], axis=1).astype(np.int64)
    return moves, cand_delta.astype(np.float64), mask


def best_move(dist: ArrayLike, tour: ArrayLike, k: int = 10) -> tuple[tuple[int, int] | None, float]:
    """最好的改进 move；没有改进时返回 ``(None, 0.0)``。

    这是 L2I 的**监督标签**（"专家在这一步会选哪个 move"）。
    """
    moves, deltas, _ = enumerate_moves(dist, tour, k=k, top=1, only_improving=True)
    if len(moves) == 0:
        return None, 0.0
    return (int(moves[0, 0]), int(moves[0, 1])), float(deltas[0])


def apply_two_opt(tour: ArrayLike, i: int, j: int) -> np.ndarray:
    """执行 2-opt：反转 ``t[i+1..j]``，返回新回路（不改原数组）。"""
    tour = np.asarray(tour, dtype=np.int64).copy()
    if not (0 <= i < j < len(tour)):
        raise ValueError(f'非法 move ({i}, {j})，需满足 0 <= i < j < n={len(tour)}')
    tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
    return tour
