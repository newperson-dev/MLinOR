"""参照解求解器：CP-SAT（小规模可证最优）与 LKH（中大规模近优）。

两者都只接受距离矩阵，内部统一放大成整数再求解（CP-SAT 与 LKH 都要求整数成本），
返回的 tour 仍然用**原始浮点矩阵**计算 cost，避免放缩带来的误差污染 gap。
"""

from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray

# 放大倍数：保留三位小数。对 TSPLIB 的整数距离没有损失，对浮点欧氏距离误差 < 1e-3。
_SCALE = 1000


def _to_int_matrix(dist: ArrayLike, scale: int = _SCALE) -> np.ndarray:
    """把距离矩阵转成非负整数矩阵（CP-SAT / LKH 的要求）。"""
    mat = np.asarray(dist, dtype=np.float64)
    if np.isinf(mat).any():
        raise ValueError('矩阵含 inf（不可达边），CP-SAT/LKH 无法直接处理，请先补全连通性')
    if np.isnan(mat).any():
        raise ValueError('矩阵含 NaN')
    return np.rint(mat * scale).astype(np.int64)


def cp_sat_solve(
    dist: ArrayLike,
    time_limit: float = 60.0,
    num_workers: int = 8,
    scale: int = _SCALE,
) -> np.ndarray:
    """用 OR-Tools CP-SAT 的 ``AddCircuit`` 求对称 TSP 的最优解。

    Args:
        dist: 距离矩阵（对称）。
        time_limit: 单实例时间上限（秒）。超时会返回当前最好解，并附 ``feasible`` 标记的语义
            由此处的返回类型保证不了 —— 需要严格最优请检查 n 是否足够小。
        num_workers: CP-SAT 内部并行线程数。

    Returns:
        长度为 n 的 tour（0..n-1 的排列）。
    """
    from ortools.sat.python import cp_model

    mat = _to_int_matrix(dist, scale)
    n = len(mat)
    if n < 3:
        return np.arange(n, dtype=np.int64)

    model = cp_model.CpModel()
    x: dict[tuple[int, int], object] = {}
    arcs = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            x[i, j] = model.NewBoolVar(f'x_{i}_{j}')
            arcs.append((i, j, x[i, j]))

    model.AddCircuit(arcs)                                   # 入度=出度=1 且为单一回路
    model.Minimize(sum(int(mat[i][j]) * x[i, j] for (i, j) in x))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = int(num_workers)
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f'CP-SAT 求解失败: {solver.StatusName(status)}')

    succ = {i: j for (i, j), var in x.items() if solver.Value(var)}
    tour = [0]
    while len(tour) < n:
        tour.append(succ[tour[-1]])
    if succ[tour[-1]] != 0 or len(set(tour)) != n:
        raise RuntimeError(f'CP-SAT 返回的不是单一回路: {tour}')

    return np.asarray(tour, dtype=np.int64)


def lkh_solve(dist: ArrayLike, scale: int = _SCALE) -> np.ndarray:
    """用 elkai（LKH 的封装）求近优解。

    中大规模上 LKH 通常能到最优或 0.1% 以内，是我们 gap 计算的"近优参照"。
    注意：它在小规模上也应该给出**真最优**，这一点由 `tests/test_baselines.py` 保证。
    """
    import elkai

    mat = _to_int_matrix(dist, scale)
    n = len(mat)
    if n < 3:
        return np.arange(n, dtype=np.int64)

    for fname in ('solve_int_matrix', 'solve_float_matrix'):
        fn = getattr(elkai, fname, None)
        if fn is not None:
            tour = [int(v) for v in fn(mat)]
            break
    else:
        raise RuntimeError(
            f'elkai 没有可用的求解函数，现有接口: {[a for a in dir(elkai) if not a.startswith("_")]}'
        )

    # 有些版本返回首尾闭合的 n+1 序列
    if len(tour) == n + 1 and tour[0] == tour[-1]:
        tour = tour[:-1]

    arr = np.asarray(tour, dtype=np.int64)
    if arr.size != n or not np.array_equal(np.sort(arr), np.arange(n)):
        raise RuntimeError(f'LKH 返回的路线不是合法排列: {tour}')

    return arr
