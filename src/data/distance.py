"""距离矩阵提供者（可插拔）与实例对象。

设计约束（详见 `dsh/02-方法与评测.md` 1.5 节）：

1. **主流程只吃矩阵**。求解、cost 计算、2-opt 增益、L2I 标签、gap 统计，全部只通过
   ``TSPInstance.dist`` 取值，关键路径上不出现"当场算欧氏距离"。
2. **一个 provider 只做一次转换**：坐标 → 矩阵。矩阵可以被缓存到磁盘复用。
3. **矩阵允许非对称**（单行道、限行、时间/费用），是否对称由 provider 声明或自动探测。
   非对称时 POMO 的 8 重对称增强必须关掉，这条由 `provider.symmetric` 驱动。

内置实现：

============================  ==================================================
``euclidean``                 二维欧氏浮点（默认，与神经组合优化文献对齐）
``tsplib_euc_2d``             TSPLIB 的 EUC_2D 口径（就地四舍五入到整数），读 TSPLIB 必须用它
``manhattan``                 曼哈顿距离，近似城市路网
``pnorm``                     p-范数，p=2 退化为欧氏
``explicit``                  直接给定矩阵（成本表、TSPLIB EXPLICIT）
``road``                      从离线 OD 表（.npy/.csv）加载的真实路网矩阵
============================  ==================================================
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- 基类


class DistanceProvider(abc.ABC):
    """把坐标（或外部数据）变成 ``n×n`` 距离矩阵的抽象基类。"""

    name: str = 'abstract'
    symmetric: bool = True

    @abc.abstractmethod
    def build(self, coords: np.ndarray | None = None) -> np.ndarray:
        """返回 ``(n, n)`` 的 ``float32`` 矩阵，对角为 0。"""

    def __repr__(self) -> str:
        return f'{type(self).__name__}(symmetric={self.symmetric})'

    @staticmethod
    def validate(matrix: np.ndarray) -> np.ndarray:
        """统一校验：方阵、至少 2 点、非负、对角归零。

        允许 ``inf``（不可达边）；解码时要把 ``inf`` 一并 mask 掉，否则 softmax 出 NaN。
        """
        mat = np.asarray(matrix, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(f'距离矩阵必须是方阵，收到 shape={mat.shape}')
        if mat.shape[0] < 2:
            raise ValueError(f'至少要 2 个点，收到 n={mat.shape[0]}')
        if np.isnan(mat).any():
            raise ValueError('距离矩阵含 NaN')
        if (mat < 0).any():
            raise ValueError('距离矩阵含负值')
        np.fill_diagonal(mat, 0.0)
        return mat


def _as_coords(coords: np.ndarray | None) -> np.ndarray:
    if coords is None:
        raise ValueError('该 provider 需要坐标输入，收到 coords=None')
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f'坐标必须是 (n, 2)，收到 shape={arr.shape}')
    if arr.shape[0] < 2:
        raise ValueError(f'至少要 2 个点，收到 n={arr.shape[0]}')
    return arr


# --------------------------------------------------------------------------- 基于坐标


class EuclideanProvider(DistanceProvider):
    """二维欧氏距离。点集版 TSP 的默认口径。"""

    name = 'euclidean'
    symmetric = True

    def build(self, coords: np.ndarray | None = None) -> np.ndarray:
        pts = _as_coords(coords)
        diff = pts[:, None, :] - pts[None, :, :]
        return self.validate(np.sqrt((diff ** 2).sum(axis=-1)))


class TSPLIBEUC2DProvider(DistanceProvider):
    """TSPLIB 的 ``EUC_2D`` 口径：**就地把欧氏距离四舍五入到最近整数**。

    ::

        rij = sqrt(xd^2 + yd^2)
        dij = nint(rij)            # 最近的整数（.5 进位）

    "四舍五入"这三个字很容易被写成"四舍五入后再不足则进一"（那其实是 ``CEIL_2D``
    的行为）。用官方 ``.opt.tour`` 反算可以直接检验：eil51 的最优回路用标准 nint
    算出来是 **426**（与公开最优值一致），用"不足进一"会变成 461，用浮点欧氏是 430。

    另外，nint 之后两个不同点的距离可能为 0（例如相距 0.4），这是 TSPLIB 的正常行为，
    不要为此加 ``max(1, ·)`` 之类的下限。
    """

    name = 'tsplib_euc_2d'
    symmetric = True

    def build(self, coords: np.ndarray | None = None) -> np.ndarray:
        pts = _as_coords(coords)
        diff = pts[:, None, :] - pts[None, :, :]
        rij = np.sqrt((diff ** 2).sum(axis=-1))     # 两点间精确距离
        mat = np.floor(rij + 0.5)                   # nint：不用 np.rint，避免 .5 的银行家舍入
        return self.validate(mat)


class ManhattanProvider(DistanceProvider):
    """曼哈顿距离，城市路网的一阶近似。"""

    name = 'manhattan'
    symmetric = True

    def build(self, coords: np.ndarray | None = None) -> np.ndarray:
        pts = _as_coords(coords)
        diff = np.abs(pts[:, None, :] - pts[None, :, :])
        return self.validate(diff.sum(axis=-1))


class PNormProvider(DistanceProvider):
    """p-范数距离；``p=2`` 等价于欧氏。"""

    name = 'pnorm'

    def __init__(self, p: float = 2.0, symmetric: bool = True) -> None:
        p = float(p)
        if p <= 0:
            raise ValueError(f'p 必须为正数，收到 {p}')
        self.p = p
        self.symmetric = bool(symmetric)

    def build(self, coords: np.ndarray | None = None) -> np.ndarray:
        pts = _as_coords(coords)
        diff = np.abs(pts[:, None, :] - pts[None, :, :])
        return self.validate((diff ** self.p).sum(axis=-1) ** (1.0 / self.p))

    def __repr__(self) -> str:
        return f'PNormProvider(p={self.p}, symmetric={self.symmetric})'


# --------------------------------------------------------------------------- 基于矩阵


def load_matrix_file(path: str | Path) -> np.ndarray:
    """从 ``.npy`` / ``.csv`` / ``.txt`` 读一个方阵。CSV 用逗号分隔，txt 用空白分隔。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'矩阵文件不存在: {path}')

    suffix = path.suffix.lower()
    if suffix == '.npy':
        mat = np.load(path)
    elif suffix in ('.csv', '.txt', '.dat'):
        delimiter = ',' if suffix == '.csv' else None
        mat = np.loadtxt(path, delimiter=delimiter)
    else:
        raise ValueError(f'不认识的矩阵文件后缀: {suffix}（支持 .npy / .csv / .txt）')

    return np.asarray(mat, dtype=np.float64)


class ExplicitMatrixProvider(DistanceProvider):
    """直接给定矩阵。

    这是最通用的形式：路网 OD 表、运费表、TSPLIB 的 ``EXPLICIT`` 段都归它。
    ``symmetric`` 默认自动探测；探测为 False 时，POMO 的对称数据增强应自动关闭。
    """

    name = 'explicit'

    def __init__(self, matrix: np.ndarray, symmetric: bool | None = None) -> None:
        mat = np.asarray(matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(f'距离矩阵必须是方阵，收到 shape={mat.shape}')

        self._matrix = mat
        self.symmetric = (
            bool(np.allclose(mat, mat.T, equal_nan=True)) if symmetric is None else bool(symmetric)
        )

    def build(self, coords: np.ndarray | None = None) -> np.ndarray:
        # 传进来的是矩阵本身，"坐标"参数在这里没有意义，显式忽略
        return self.validate(self._matrix.copy())


class RoadMatrixProvider(ExplicitMatrixProvider):
    """从离线 OD 表加载的真实路网矩阵。

    真实路网常见的三件事，这个 provider 都能表达：

    * 非对称（单行道、限行、上下坡）
    * 不满足三角不等式（绕行成本）
    * 矩阵里的值是"时间"或"费用"，不是"距离"

    Args:
        path: ``.npy`` / ``.csv`` / ``.txt`` 文件。
        scale: 统一缩放系数，例如秒 → 分钟就填 ``1/60``。
        symmetric: 留空则自动探测。
    """

    name = 'road'

    def __init__(
        self,
        path: str | Path,
        scale: float = 1.0,
        symmetric: bool | None = None,
    ) -> None:
        mat = load_matrix_file(path) * float(scale)
        super().__init__(mat, symmetric=symmetric)
        self.path = str(Path(path))


# --------------------------------------------------------------------------- 注册表


_REGISTRY: dict[str, type[DistanceProvider]] = {}


def register(cls: type[DistanceProvider]) -> type[DistanceProvider]:
    """把一个 provider 注册进工厂表（供 yaml 里的 `distance.name` 引用）。"""
    _REGISTRY[cls.name] = cls
    return cls


for _cls in (
    EuclideanProvider,
    TSPLIBEUC2DProvider,
    ManhattanProvider,
    PNormProvider,
    ExplicitMatrixProvider,
    RoadMatrixProvider,
):
    register(_cls)


def available_providers() -> list[str]:
    """所有可用的 provider 名字，用于报错提示和命令行补全。"""
    return sorted(_REGISTRY)


def make_provider(spec: str | dict | None = None, **kwargs: Any) -> DistanceProvider:
    """按配置造一个 provider。

    ``spec`` 支持三种写法，与 yaml 的 ``distance`` 段一一对应::

        make_provider('euclidean')
        make_provider({'name': 'pnorm', 'params': {'p': 3}})      # = yaml 的 distance 段
        make_provider('explicit', matrix=my_matrix)

    ``kwargs`` 会覆盖 ``spec['params']`` 里的同名项。
    """
    if spec is None:
        spec = {'name': 'euclidean'}

    if isinstance(spec, str):
        name, params = spec, {}
    elif isinstance(spec, dict):
        name = spec.get('name', 'euclidean')
        params = dict(spec.get('params') or {})
    else:
        raise TypeError(f'distance 配置必须是字符串或字典，收到 {type(spec).__name__}')

    params.update(kwargs)

    try:
        cls = _REGISTRY[name]
    except KeyError:
        raise KeyError(
            f'未知的距离类型 `{name}`，可用: {available_providers()}'
        ) from None

    try:
        return cls(**params)
    except TypeError as exc:
        raise TypeError(f'构造 {name} 失败：参数不匹配（{exc}）') from exc


# --------------------------------------------------------------------------- 实例


@dataclass
class TSPInstance:
    """一个 TSP 实例：**距离矩阵是唯一的 cost 真源**，坐标只用来画图和可视化。"""

    dist: np.ndarray
    coords: np.ndarray | None = None
    name: str = ''

    def __post_init__(self) -> None:
        self.dist = DistanceProvider.validate(self.dist)
        if self.coords is not None:
            self.coords = np.asarray(self.coords, dtype=np.float32)

    @property
    def n(self) -> int:
        return int(self.dist.shape[0])

    def tour_cost(self, tour) -> float:
        """闭合回路的代价，全程只查 `dist`。"""
        tour = self.check_tour(tour)
        return float(self.dist[tour, np.roll(tour, -1)].sum())

    def check_tour(self, tour) -> np.ndarray:
        """校验 tour 是 0..n-1 的合法排列，返回 int 数组。"""
        arr = np.asarray(tour).astype(np.int64).ravel()
        if arr.size != self.n or not np.array_equal(np.sort(arr), np.arange(self.n)):
            raise ValueError(f'tour 必须是 0..{self.n - 1} 的排列，收到 {arr.tolist()}')
        return arr

    def __repr__(self) -> str:
        return f'TSPInstance(n={self.n}, name={self.name!r})'
