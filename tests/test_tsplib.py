"""TSPLIB 读取 + anytime 基线的测试（CPU，毫秒级）。

用合成的 .tsp 文件验证解析与距离口径，避免"等数据集下载好才发现读不了"。
"""

import gzip

import numpy as np
import pytest

from src.baselines.anytime import anytime_two_opt, cost_at_budget, tour_cost
from src.data.instances import build_instances
from src.data.tsplib import KNOWN_OPTIMA, find_tsplib, load_tsplib_set, read_tsp

TSP_TEXT = """NAME : demo3
COMMENT : synthetic test instance
TYPE : TSP
DIMENSION : 3
EDGE_WEIGHT_TYPE : EUC_2D
NODE_COORD_SECTION
1 0.0 0.0
2 0.4 0.0
3 1.5 0.0
EOF
"""


def _write(tmp_path, name='demo3.tsp', gz=False):
    path = tmp_path / name
    if gz:
        with gzip.open(path, 'wt', encoding='utf-8') as fh:
            fh.write(TSP_TEXT)
    else:
        path.write_text(TSP_TEXT, encoding='utf-8')
    return path


def test_read_tsp_uses_tsplib_nint_rule(tmp_path):
    """坐标 (0,0) (0.4,0) (1.5,0) → nint 后就地取整：0.4→0、1.5→2、1.1→1。"""
    inst = read_tsp(_write(tmp_path))

    assert inst.n == 3
    assert inst.name == 'demo3'
    expected = np.array([[0, 0, 2], [0, 0, 1], [2, 1, 0]], dtype=np.float32)
    assert np.array_equal(inst.dist, expected), '必须走 TSPLIB 的 nint 四舍五入口径'


def test_read_tsp_gz(tmp_path):
    inst = read_tsp(_write(tmp_path, 'demo3.tsp.gz', gz=True))
    assert inst.n == 3


def test_find_and_load(tmp_path):
    _write(tmp_path, 'eil51.tsp')
    _write(tmp_path, 'bern.tsp.gz', gz=True)   # 内容是 demo3，只是文件名不同

    found = find_tsplib(tmp_path)
    assert 'eil51' in found and 'bern' in found

    insts = load_tsplib_set(tmp_path, ['eil51'])
    assert len(insts) == 1
    assert insts[0].n == 3
    # 名字来自文件里的 NAME，所以最优值查不到（这是正确行为：不能乱配）
    assert insts[0].optimum is None


def test_known_optima():
    assert KNOWN_OPTIMA['eil51'] == 426
    assert KNOWN_OPTIMA['berlin52'] == 7542
    assert KNOWN_OPTIMA['st70'] == 675
    assert KNOWN_OPTIMA['kroA100'] == 21282
    assert KNOWN_OPTIMA['lin318'] == 42029


def test_anytime_curve_is_monotone():
    inst = build_instances(n=25, num=1, seed=0)[0]

    _tour, curve = anytime_two_opt(inst.dist, time_budget_ms=20.0)

    assert len(curve) >= 1
    costs = [p['best'] for p in curve]
    assert all(costs[i] <= costs[i - 1] + 1e-9 for i in range(1, len(costs))), '最好解必须单调不升'
    assert all(curve[i]['ms'] >= curve[i - 1]['ms'] for i in range(1, len(curve)))


def test_cost_at_budget_falls_back_to_first_restart():
    inst = build_instances(n=20, num=1, seed=1)[0]
    tour, curve = anytime_two_opt(inst.dist, time_budget_ms=10.0)

    assert cost_at_budget(curve, 0.0) == pytest.approx(curve[0]['best'])
    assert cost_at_budget(curve, 1e9) == pytest.approx(curve[-1]['best'])
    assert tour_cost(inst.dist, tour) <= curve[0]['best'] + 1e-9