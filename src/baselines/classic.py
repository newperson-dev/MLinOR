"""经典启发式基线：随机、最近邻、贪心插入、2-opt。

**全部只接收距离矩阵**，不接受坐标、不现算欧氏距离 —— 与 `dsh/02-方法与评测.md`
1.5 节的距离接口约定一致。这样同一份代码既能跑欧氏实例，也能跑非对称的路网矩阵。

复杂度（n = 城市数）：

====================  ==================  ==========================================
``random_tour``       O(n)                下界锚点，用来证明指标没写反
``nearest_neighbor``  O(n^2)              最朴素的贪婪，L2C 至少要显著赢它
``greedy_insertion``  O(n^3)（向量化）     最便宜的插入位置，经典构造启发式
``two_opt``           O(n^2)/轮            传统局部搜索，L2I 必须对标它
====================  ==================  ==========================================
"""

from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray


# --------------------------------------------------------------------------- 构造式


def random_tour(dist: ArrayLike, rng: np.random.Generator | None = None) -> np.ndarray:
    """随机排列。作为"什么都没做"的下界锚点。"""
    n = len(dist)
    rng = np.random.default_rng(0) if rng is None else rng
    return rng.permutation(n)


def nearest_neighbor(dist: ArrayLike, start: int = 0) -> np.ndarray:
    """最近邻：每步去最近的未访问点。O(n^2)。"""
    dist = np.asarray(dist, dtype=np.float64)
    n = len(dist)
    if n < 2:
        raise ValueError(f'n 必须 >= 2，收到 {n}')

    unvisited = np.ones(n, dtype=bool)
    unvisited[start] = False

    tour = np.empty(n, dtype=np.int64)
    tour[0] = start
    current = start

    for step in range(1, n):
        # 已访问的点置 inf，取最近
        candidates = np.where(unvisited, dist[current], np.inf)
        nxt = int(np.argmin(candidates))
        if not np.isfinite(candidates[nxt]):
            raise ValueError('存在不可达边（inf），最近邻无法继续；请先处理连通性')
        tour[step] = nxt
        unvisited[nxt] = False
        current = nxt

    return tour


def greedy_insertion(dist: ArrayLike, start: int = 0) -> np.ndarray:
    """最便宜插入（cheapest insertion）：每次把"插入代价最小"的点插到最合适的位置。

    插入代价 = ``d[a, u] + d[u, b] - d[a, b]``，其中 (a, b) 是当前回路的一条边。
    每一步对所有（未访问点 × 当前边）向量化计算，整体约 O(n^3) 但常数很小。
    """
    dist = np.asarray(dist, dtype=np.float64)
    n = len(dist)
    if n < 3:
        return np.arange(n, dtype=np.int64)

    # 初始回路：起点 + 距它最近的一个点
    first = int(np.argmin(np.where(np.arange(n) == start, np.inf, dist[start])))
    tour = [start, first]
    remaining = np.ones(n, dtype=bool)
    remaining[[start, first]] = False

    while remaining.any():
        tour_arr = np.asarray(tour, dtype=np.int64)
        nxt_arr = np.roll(tour_arr, -1)
        rem = np.flatnonzero(remaining)

        # d[a, u] → (边数, 未访问点数)；d[u, b] 同理，转置对齐
        to_u = dist[np.ix_(tour_arr, rem)]                      # (m, k)
        from_u = dist[np.ix_(rem, nxt_arr)].T                   # (k, m) -> 转置后 (m, k)
        edge_cost = dist[tour_arr, nxt_arr][:, None]            # (m, 1)

        delta = to_u + from_u - edge_cost                       # (m, k)
        best_edge, best_idx = np.unravel_index(int(np.argmin(delta)), delta.shape)

        node = int(rem[best_idx])
        tour.insert(int(best_edge) + 1, node)                   # 插在边 (tour[i], tour[i+1]) 之间
        remaining[node] = False

    return np.asarray(tour, dtype=np.int64)


# --------------------------------------------------------------------------- 改进式


def two_opt(
    dist: ArrayLike,
    tour: ArrayLike | None = None,
    max_passes: int = 500,
    tol: float = 1e-9,
) -> np.ndarray:
    """经典 2-opt 局部搜索（best improvement，按轮向量化）。

    Args:
        dist: 距离矩阵。
        tour: 初始回路；``None`` 时用最近邻的结果。
        max_passes: 最多多少轮，防止病态实例上跑太久。

    Returns:
        改进后的回路（长度与 n 相同）。

    每轮把所有 ``i < j`` 的候选反转一次性算出增量::

        delta(i, j) = d[t_i, t_j] + d[t_{i+1}, t_{j+1}]
                      - d[t_i, t_{i+1}] - d[t_j, t_{j+1}]

    取最小的负增量执行（反转 ``t[i+1..j]``），直到没有改进为止。
    """
    dist = np.asarray(dist, dtype=np.float64)
    n = len(dist)
    if n < 4:
        return np.arange(n, dtype=np.int64) if tour is None else np.asarray(tour, dtype=np.int64).copy()

    t = (nearest_neighbor(dist) if tour is None else np.asarray(tour, dtype=np.int64)).copy()

    valid = np.triu(np.ones((n, n), dtype=bool), k=2)   # j >= i+2
    valid[0, n - 1] = False                            # 整段反转等价于不变，排除

    for _ in range(max_passes):
        nxt = np.roll(t, -1)
        d_ij = dist[np.ix_(t, t)]                      # d[t_i, t_j]
        d_next_next = dist[np.ix_(nxt, nxt)]           # d[t_{i+1}, t_{j+1}]
        edge = dist[t, nxt]                            # d[t_i, t_{i+1}]

        delta = d_ij + d_next_next - edge[:, None] - edge[None, :]
        delta = np.where(valid, delta, np.inf)

        flat = int(np.argmin(delta))
        i, j = divmod(flat, n)
        if delta[i, j] >= -tol:
            break

        t[i + 1 : j + 1] = t[i + 1 : j + 1][::-1]

    return t


# --------------------------------------------------------------------------- 工厂

BASELINES = {
    'random': random_tour,
    'nearest_neighbor': nearest_neighbor,
    'greedy_insertion': greedy_insertion,
    'two_opt': two_opt,
}


def solve_baseline(name: str, dist: ArrayLike, seed: int = 0) -> np.ndarray:
    """按名字调用基线。``two_opt`` 的初始解用最近邻。"""
    if name not in BASELINES:
        raise KeyError(f'未知基线 `{name}`，可用: {sorted(BASELINES)}')

    if name == 'random':
        return random_tour(dist, np.random.default_rng(seed))
    return BASELINES[name](dist)
