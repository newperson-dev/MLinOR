"""实例生成、固定种子测试集与磁盘缓存。

三种坐标分布（对应评测方案里的"同分布测试"与"分布偏移测试"）：

=========  ==========================================================================
uniform    单位正方形均匀分布，训练与主测试的默认分布
cluster    高斯簇，模拟"客户围绕几个配送中心聚集"，用来测分布偏移下的泛化
grid       近似网格，模拟规整街区，同样用于分布偏移
=========  ==========================================================================

``integer=True`` 时坐标是 ``[0, span)`` 的整数。做"CP-SAT / LKH / 暴力枚举"三方交叉
验证时必须用整数坐标，否则浮点误差会把"相等"判成不相等。

约定：本模块只负责**造数据**，cost 一律通过 ``TSPInstance.tour_cost``（即只查 dist）计算。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from .distance import ExplicitMatrixProvider, TSPInstance, make_provider

# --------------------------------------------------------------------------- 坐标生成器
# 统一签名：(num, n, rng, integer, span) -> (num, n, 2) float32


def uniform_coords(
    num: int, n: int, rng: np.random.Generator, integer: bool = False, span: int = 100
) -> np.ndarray:
    """单位正方形均匀分布。"""
    if integer:
        return rng.integers(0, span, size=(num, n, 2)).astype(np.float32)
    return rng.random((num, n, 2)).astype(np.float32)


def clustered_coords(
    num: int,
    n: int,
    rng: np.random.Generator,
    integer: bool = False,
    span: int = 100,
    clusters: int = 5,
    std: float = 0.05,
) -> np.ndarray:
    """高斯簇分布：先随机放 ``clusters`` 个中心，再把点撒在中心周围。"""
    centers = rng.random((num, clusters, 2))                       # (num, c, 2)
    which = rng.integers(0, clusters, size=(num, n))               # (num, n)
    picked = np.take_along_axis(centers, which[..., None], axis=1)  # (num, n, 2)
    pts = picked + rng.normal(0.0, std, size=(num, n, 2))
    pts = np.clip(pts, 0.0, 1.0)

    if integer:
        pts = np.rint(pts * (span - 1))
    return pts.astype(np.float32)


def grid_coords(
    num: int,
    n: int,
    rng: np.random.Generator,
    integer: bool = False,
    span: int = 100,
    jitter: float = 0.02,
) -> np.ndarray:
    """近似网格分布；``jitter>0`` 时每个实例再加一点扰动，避免 num 个实例完全相同。"""
    side = int(np.ceil(np.sqrt(n)))
    xs, ys = np.meshgrid(np.arange(side), np.arange(side))
    base = np.stack([xs.ravel(), ys.ravel()], axis=1)[:n].astype(np.float64)
    base = base / max(side - 1, 1)                                  # 归一化到 [0, 1]

    pts = np.repeat(base[None, :, :], num, axis=0)
    if jitter > 0:
        pts = pts + rng.normal(0.0, jitter, size=pts.shape)
    pts = np.clip(pts, 0.0, 1.0)

    if integer:
        pts = np.rint(pts * (span - 1))
    return pts.astype(np.float32)


DISTRIBUTIONS: dict[str, Callable[..., np.ndarray]] = {
    'uniform': uniform_coords,
    'cluster': clustered_coords,
    'grid': grid_coords,
}


# --------------------------------------------------------------------------- 造实例


def build_instances(
    dist_spec: str | dict | None = None,
    n: int = 20,
    num: int = 1,
    seed: int = 0,
    distribution: str = 'uniform',
    integer: bool = False,
    span: int = 100,
    **gen_kwargs,
) -> list[TSPInstance]:
    """生成 ``num`` 个规模为 ``n`` 的实例。

    Args:
        dist_spec: 距离配置，等同 yaml 的 ``distance`` 段（字符串或 ``{name, params}``）。
        n: 每实例节点数。
        num: 实例个数。
        seed: 随机种子；同 (n, num, seed, distribution, integer, span) 必然得到同一批实例。
        distribution: ``uniform`` / ``cluster`` / ``grid``。
        integer: 坐标是否取整数（三方交叉验证时必须为 True）。
        span: 整数坐标的上界。
        **gen_kwargs: 透传给分布生成器（如 ``clusters``、``std``、``jitter``）。

    Returns:
        ``TSPInstance`` 列表，每个实例都带 ``coords`` 与 ``dist``。
    """
    n, num, span = int(n), int(num), int(span)
    if n < 2:
        raise ValueError(f'n 必须 >= 2，收到 {n}')
    if num < 1:
        raise ValueError(f'num 必须 >= 1，收到 {num}')
    if distribution not in DISTRIBUTIONS:
        raise KeyError(f'未知分布 `{distribution}`，可用: {sorted(DISTRIBUTIONS)}')

    provider = make_provider(dist_spec)
    if isinstance(provider, ExplicitMatrixProvider):
        raise ValueError(
            '积分矩阵类 provider（explicit/road）不需要坐标，'
            '请直接用 TSPInstance(dist=矩阵) 构造，不要走 build_instances'
        )

    rng = np.random.default_rng(seed)
    coords_all = DISTRIBUTIONS[distribution](num, n, rng, integer=integer, span=span, **gen_kwargs)

    instances: list[TSPInstance] = []
    for i in range(num):
        coords = coords_all[i]
        instances.append(
            TSPInstance(
                dist=provider.build(coords),
                coords=coords,
                name=f'{distribution}-n{n}-seed{seed}-{i}',
            )
        )
    return instances


def random_matrix_instances(
    n: int = 20,
    num: int = 1,
    seed: int = 0,
    low: float = 0.0,
    high: float = 1.0,
) -> list[TSPInstance]:
    """随机对称距离矩阵：**不用坐标**，两两"距离"取独立均匀随机数。

    用途：验证整条评估链路（cost / 2-opt / L2I 特征 / LKH）只依赖距离矩阵，
    不偷偷假设欧氏几何。由此生成的矩阵一般**不满足三角不等式**，更像"随机运费表"。

    注意：
        * POMO 的输入需要节点特征（坐标），这一族实例没有坐标，L2C 跑不了；
        * 对角线置 0，矩阵离散化交给调用方（LKH 会自己放大成整数）。
    """
    n, num = int(n), int(num)
    if n < 3:
        raise ValueError(f'n 必须 >= 3，收到 {n}')
    rng = np.random.default_rng(seed)

    instances: list[TSPInstance] = []
    for i in range(num):
        upper = rng.uniform(low, high, size=(n, n))
        mat = np.triu(upper, 1)
        mat = mat + mat.T
        np.fill_diagonal(mat, 0.0)
        mat = ExplicitMatrixProvider(mat).build()          # 体检：非负、方阵
        instances.append(
            TSPInstance(
                dist=mat,
                coords=None,
                name=f'random-matrix-n{n}-seed{seed}-{i}',
            )
        )
    return instances


def build_batch(
    dist_spec: str | dict | None = None,
    n: int = 20,
    batch: int = 1,
    seed: int = 0,
    distribution: str = 'uniform',
    integer: bool = False,
    span: int = 100,
    **gen_kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """生成一批实例的数组形式，训练循环用。

    Returns:
        ``(coords, dist)``，形状分别为 ``(batch, n, 2)`` 与 ``(batch, n, n)``，均为 float32。
    """
    instances = build_instances(
        dist_spec=dist_spec,
        n=n,
        num=batch,
        seed=seed,
        distribution=distribution,
        integer=integer,
        span=span,
        **gen_kwargs,
    )
    return stack_coords(instances), stack_dist(instances)


def make_eval_set(
    dist_spec: str | dict | None = None,
    n: int = 20,
    num: int = 1000,
    seed: int = 0,
    distribution: str = 'uniform',
    integer: bool = False,
    span: int = 100,
    cache_path: str | Path | None = None,
    **gen_kwargs,
) -> list[TSPInstance]:
    """生成（或从缓存读取）固定测试集。

    ``cache_path`` 给了就读写磁盘：同一个文件第二次调用直接加载，避免每次评测重算。
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.is_file():
            return load_instances(cache_path)

    instances = build_instances(
        dist_spec=dist_spec,
        n=n,
        num=num,
        seed=seed,
        distribution=distribution,
        integer=integer,
        span=span,
        **gen_kwargs,
    )

    if cache_path is not None:
        save_instances(instances, cache_path)
    return instances


# --------------------------------------------------------------------------- 存取


def stack_coords(instances: list[TSPInstance]) -> np.ndarray:
    """把一批实例的坐标堆成 ``(m, n, 2)``。缺坐标时报错。"""
    if any(inst.coords is None for inst in instances):
        raise ValueError('有实例没有 coords，无法堆叠（矩阵类实例只能取 dist）')
    return np.stack([inst.coords for inst in instances], axis=0).astype(np.float32)


def stack_dist(instances: list[TSPInstance]) -> np.ndarray:
    """把一批实例的距离矩阵堆成 ``(m, n, n)``。"""
    return np.stack([inst.dist for inst in instances], axis=0).astype(np.float32)


def save_instances(instances: list[TSPInstance], path: str | Path) -> Path:
    """存成 ``.npz``（压缩）。同时记录 name，便于回溯。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    has_coords = all(inst.coords is not None for inst in instances)
    payload = {
        'dist': stack_dist(instances),
        'names': np.array([inst.name for inst in instances]),
        'has_coords': np.array([has_coords]),
    }
    if has_coords:
        payload['coords'] = stack_coords(instances)

    np.savez_compressed(path, **payload)
    return path


def load_instances(path: str | Path) -> list[TSPInstance]:
    """读回 ``save_instances`` 存的 ``.npz``。"""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        dists = data['dist']
        names = data['names']
        has_coords = bool(data['has_coords'][0])
        coords = data['coords'] if has_coords else None

    instances = []
    for i in range(dists.shape[0]):
        instances.append(
            TSPInstance(
                dist=dists[i],
                coords=None if coords is None else coords[i],
                name=str(names[i]),
            )
        )
    return instances


# --------------------------------------------------------------------------- 转 torch


def to_torch(coords: np.ndarray | None, dist: np.ndarray, device: str = 'cuda'):
    """把 numpy 实例数组转成 torch 张量（float32）。"""
    import torch

    dist_t = torch.as_tensor(dist, dtype=torch.float32, device=device)
    coords_t = None if coords is None else torch.as_tensor(coords, dtype=torch.float32, device=device)
    return coords_t, dist_t
