"""多起点 2-opt 的 anytime 曲线 —— 用来做"等推理时间"的公平对比。

为什么需要它：L2I 的推理时间是 2-opt 的 4~5 倍（43.7 ms vs 9.3 ms）。老师一定会问
"那给 2-opt 同样多时间，多跑几次不就行了？"——这个模块就是用来回答的。

做法：**逐步增加重启次数**，每次重启记录（累计耗时, 当前最好解），形成一条随时可停的曲线。
在任意时间点 t，曲线上最后一条 ≤ t 的记录就是"2-opt 在 t 毫秒内能做到的最好"。
这样就不需要猜"k 取几才公平"。

复杂度说明（回答"是不是 NP"）：

* TSP 求最优是 NP-hard，但"跑一遍 2-opt"本身是多项式：每轮 O(n²) 扫描；
* 重启次数 k 的成本是**线性**增长（每次约 9 ms @ n=100）；
* 指数级增长的是 **k-opt 的邻域**（每步约 O(n^k)），所以这里不碰 3-opt 以上。
"""

from __future__ import annotations

import time

import numpy as np

from .classic import nearest_neighbor, two_opt


def tour_cost(dist: np.ndarray, tour: np.ndarray) -> float:
    tour = np.asarray(tour, dtype=np.int64)
    return float(dist[tour, np.roll(tour, -1)].sum())


def anytime_two_opt(
    dist: np.ndarray,
    k: int = 10,
    time_budget_ms: float = 100.0,
    max_restarts: int = 500,
) -> tuple[np.ndarray, list[dict]]:
    """多起点 2-opt 的 anytime 曲线。

    起点依次取 0, 1, 2, ...（确定性，可复现）。每次重启都跑到局部最优。

    Returns:
        ``(best_tour, curve)``；``curve`` 每项 ``{'restarts': int, 'ms': float, 'best': float}``。
    """
    n = len(dist)
    best_cost = np.inf
    best_tour = np.arange(n, dtype=np.int64)
    curve: list[dict] = []

    started = time.perf_counter()

    for restart in range(int(max_restarts)):
        start = restart % n
        tour = nearest_neighbor(dist, start=start)
        tour = two_opt(dist, tour, max_passes=200)
        cost = tour_cost(dist, tour)

        if cost < best_cost:
            best_cost = cost
            best_tour = tour

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        curve.append({'restarts': restart + 1, 'ms': elapsed_ms, 'best': best_cost})

        if elapsed_ms >= time_budget_ms:
            break

    return best_tour, curve


def cost_at_budget(curve: list[dict], budget_ms: float) -> float:
    """曲线上"预算内最好"的代价。

    第一次重启超过预算时，仍然返回第一次重启的结果（因为那是"至少跑一次 2-opt"的结果），
    这样对比不会因为"预算太小"而变得不公平。
    """
    if not curve:
        raise ValueError('curve 为空')
    best = curve[0]['best']
    for point in curve:
        if point['ms'] <= budget_ms:
            best = point['best']
        else:
            break
    return float(best)
