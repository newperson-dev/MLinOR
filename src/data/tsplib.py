"""TSPLIB 读取：真实公开算例。

这是为了回应老师"数据要有明确出处、不要拿随机数据糊弄"那条要求。
随机 uniform 实例是 TSP 文献的标准协议（Kool 2019 / Kwon 2020 都用它），
但应用侧的说服力还要靠公开算例。

**数据出处（写进 PPT）**：

* Reinelt, G. (1991). TSPLIB — A Traveling Salesman Problem Library.
  ORSA Journal on Computing 3(4): 376–384.
* 官方站点：https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/
* 最优值表：https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html

**距离口径**：这些实例几乎都是 ``EUC_2D``，必须用 TSPLIB 的 nint 规则
（`TSPLIBEUC2DProvider`，见 `src/data/distance.py`）——**把浮点欧氏距离四舍五入到最近整数**。
用官方 ``.opt.tour`` 反算可以校验：eil51 的最优回路必须正好是 426（用浮点欧氏会得到 430，
用"不足则进一"会得到 461，两种都不对）。
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

from .distance import TSPInstance, TSPLIBEUC2DProvider

# 官方公开最优值（TSP-BEST.html，2026-12 核对）
KNOWN_OPTIMA: dict[str, int] = {
    'burma14': 3323, 'ulysses16': 6859, 'gr17': 2085, 'gr21': 2707, 'ulysses22': 7013,
    'gr24': 1272, 'fri26': 937, 'bayg29': 1610, 'bays29': 2020, 'dantzig42': 699,
    'swiss42': 1273, 'att48': 10628, 'gr48': 5046, 'hk48': 11461, 'eil51': 426,
    'berlin52': 7542, 'brazil58': 25395, 'st70': 675, 'eil76': 538, 'pr76': 108159,
    'rat99': 1211, 'kroA100': 21282, 'kroB100': 22141, 'kroC100': 20749,
    'kroD100': 21294, 'kroE100': 22068, 'rd100': 7910, 'eil101': 629, 'lin105': 14379,
    'pr107': 44303, 'gr120': 6942, 'ch130': 6110, 'ch150': 6528, 'kroA150': 26524,
    'kroB150': 26130, 'lin318': 42029, 'rd400': 15281, 'pr439': 107217, 'pcb442': 50778,
    'a280': 2579,
}

# 主表用（n=100，与训练规模一致）+ 零样本跨规模
PRIMARY = ['kroA100', 'kroB100', 'kroC100', 'kroD100']
CROSS_SCALE = ['eil51', 'berlin52', 'st70', 'eil101', 'rd100', 'ch130']
DEFAULT_SET = PRIMARY + CROSS_SCALE


def read_tsp(path: str | Path) -> TSPInstance:
    """读一个 TSPLIB 的 ``.tsp`` / ``.tsp.gz`` 文件。

    只处理 ``EUC_2D``（本课题用到的实例全是这一种），其它类型直接报错而不是悄悄算错。
    """
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8', errors='replace') as fh:
            text = fh.read()
    else:
        text = path.read_text(encoding='utf-8', errors='replace')

    name: str | None = None
    dimension: int | None = None
    edge_weight_type: str | None = None
    coords: dict[int, tuple[float, float]] = {}
    in_coords = False

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line == 'EOF':
            continue
        if line.startswith('NODE_COORD_SECTION'):
            in_coords = True
            continue
        if in_coords:
            parts = line.split()
            if len(parts) >= 3 and parts[0].lstrip('-').isdigit():
                coords[int(parts[0])] = (float(parts[1]), float(parts[2]))
            elif line in ('DISPLAY_DATA_SECTION', 'TOUR_SECTION'):
                in_coords = False
            continue
        if line.startswith('NAME'):
            name = line.split(':', 1)[1].strip()
        elif line.startswith('DIMENSION'):
            dimension = int(line.split(':', 1)[1].strip())
        elif line.startswith('EDGE_WEIGHT_TYPE'):
            edge_weight_type = line.split(':', 1)[1].strip()

    if edge_weight_type != 'EUC_2D':
        raise ValueError(f'{path.name}: 只支持 EUC_2D，收到 {edge_weight_type!r}')
    if not coords:
        raise ValueError(f'{path.name}: 没解析到 NODE_COORD_SECTION')

    ids = sorted(coords)
    n = len(ids)
    if dimension is not None and dimension != n:
        raise ValueError(f'{path.name}: DIMENSION={dimension} 但解析到 {n} 个坐标')

    arr = np.asarray([coords[i] for i in ids], dtype=np.float64)
    dist = TSPLIBEUC2DProvider().build(arr)

    name = (name or path.stem.replace('.tsp', '')).strip()
    inst = TSPInstance(dist=dist, coords=arr.astype(np.float32), name=name)
    inst.optimum = KNOWN_OPTIMA.get(name)      # 可能为 None（未知最优值）
    return inst


def find_tsplib(directory: str | Path) -> dict[str, Path]:
    """在目录（递归）里找出所有 .tsp / .tsp.gz，返回 ``{name: path}``。"""
    directory = Path(directory)
    if not directory.is_dir():
        return {}
    found: dict[str, Path] = {}
    for path in sorted(directory.rglob('*')):
        if path.suffix == '.tsp':
            found[path.stem] = path
        elif path.suffix == '.gz' and path.name.endswith('.tsp.gz'):
            found[path.name[: -len('.tsp.gz')]] = path
    return found


def load_tsplib_set(
    directory: str | Path,
    names: list[str] | None = None,
) -> list[TSPInstance]:
    """按名字列表读取实例；``names=None`` 表示读目录里找到的全部。

    最优值优先从目录下的 ``optima.json`` 读（由 ``scripts/common/prepare_tsplib.py`` 生成），
    读不到再用内置的 ``KNOWN_OPTIMA``。
    """
    directory = Path(directory)
    found = find_tsplib(directory)
    if names is None:
        names = sorted(found)

    optima = dict(KNOWN_OPTIMA)
    extra = directory / 'optima.json'
    if extra.is_file():
        import json

        try:
            optima.update({k: int(v) for k, v in json.loads(extra.read_text(encoding='utf-8')).items()})
        except (ValueError, TypeError):
            pass

    instances = []
    for name in names:
        if name not in found:
            raise FileNotFoundError(
                f'找不到 TSPLIB 实例 `{name}`（在 {directory} 下递归搜索 .tsp/.tsp.gz）。'
                f'现有：{sorted(found)[:10]}...'
            )
        inst = read_tsp(found[name])
        inst.optimum = optima.get(inst.name)
        instances.append(inst)
    return instances
