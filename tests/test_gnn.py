"""L2I 图网络模块的测试（CPU，秒级）。

要守住的：
    1. 构图正确 —— 巡回边一定在边集里、编号不越界、特征全是有限值；
    2. 图表示与"巡回起点"无关（同一回路换个起点，节点特征不变）；
    3. 拼接多张图时偏移正确（这是最容易写错、又最难发现的地方）；
    4. 打分函数输出的个数等于候选数。
"""

import numpy as np
import pytest
import torch

from src.baselines.classic import nearest_neighbor
from src.data.instances import build_instances
from src.l2i.gnn import (
    CAND_FEATURES,
    EDGE_FEATURES,
    NODE_FEATURES,
    GNNScorer,
    build_graph,
    candidate_tensors,
    merge_graphs,
    state_payload,
)
from src.l2i.moves import enumerate_moves


def _state(n: int = 12, seed: int = 0, k: int = 5):
    inst = build_instances(n=n, num=1, seed=seed)[0]
    tour = nearest_neighbor(inst.dist)
    moves, _deltas, _mask = enumerate_moves(inst.dist, tour, k=k, top=6, only_improving=True)
    return inst.dist, tour, moves, k


def test_build_graph_shapes_and_ranges():
    dist, tour, _moves, k = _state()
    g = build_graph(dist, tour, k)

    assert g['node'].shape == (len(tour), NODE_FEATURES)
    assert g['edge_attr'].shape[1] == EDGE_FEATURES
    assert g['edge_index'].shape[0] == 2
    assert g['edge_index'].min() >= 0
    assert g['edge_index'].max() < len(tour)
    assert np.isfinite(g['node']).all()
    assert np.isfinite(g['edge_attr']).all()


def test_tour_edges_are_marked():
    dist, tour, _moves, k = _state()
    g = build_graph(dist, tour, k)

    flag_col = g['edge_attr'][:, 1]
    assert (flag_col == 1).sum() > 0, '巡回边必须有 is_tour 标记'

    pairs = {(int(a), int(b)) for a, b in g['edge_index'].T}
    for idx in range(len(tour)):
        a, b = int(tour[idx]), int(tour[(idx + 1) % len(tour)])
        assert (a, b) in pairs and (b, a) in pairs, '巡回边应双向出现在边集里'


def test_graph_is_invariant_to_tour_rotation():
    """同一回路换个起点，节点特征必须完全一致（否则模型会依赖起点，泛化变差）。"""
    dist, tour, _moves, k = _state()
    g1 = build_graph(dist, tour, k)
    g2 = build_graph(dist, np.roll(tour, 3), k)

    assert np.allclose(g1['node'], g2['node'], atol=1e-6)


def test_candidate_tensors():
    dist, tour, moves, _k = _state()
    c = candidate_tensors(dist, tour, moves)

    assert c['nodes'].shape == (len(moves), 4)
    assert c['feat'].shape == (len(moves), CAND_FEATURES)
    assert c['nodes'].min() >= 0
    assert c['nodes'].max() < len(tour)
    assert np.isfinite(c['feat']).all()


def test_merge_graphs_offsets():
    dist, tour, moves, k = _state()
    payloads = [state_payload(dist, tour, moves, k) for _ in range(3)]

    merged = merge_graphs([p['graph'] for p in payloads], [p['cand'] for p in payloads])

    total_nodes = sum(len(tour) for _ in payloads)
    assert merged['node'].shape[0] == total_nodes
    assert merged['edge_index'].max() < total_nodes
    assert merged['cand_nodes'].max() < total_nodes
    assert sum(merged['lengths']) == merged['cand_nodes'].shape[0]

    # 第二张图的节点编号应该整体偏移 n
    n = len(tour)
    second = merged['cand_nodes'][merged['lengths'][0] : merged['lengths'][0] + merged['lengths'][1]]
    assert second.min() >= n


def test_scorer_forward_and_pick():
    dist, tour, moves, k = _state()
    payload = state_payload(dist, tour, moves, k)
    batch = merge_graphs([payload['graph']], [payload['cand']])

    scorer = GNNScorer(hidden=16, head_hidden=16)
    scores = scorer(batch)

    assert scores.shape == (len(moves),)
    assert torch.isfinite(scores).all()

    pick = scorer.pick(batch)
    assert 0 <= pick < len(moves)


def test_gnn_shapes_are_finite_on_repeated_forward():
    dist, tour, moves, k = _state()
    payload = state_payload(dist, tour, moves, k)
    batch = merge_graphs([payload['graph']], [payload['cand']])

    scorer = GNNScorer(hidden=16, head_hidden=16)
    for _ in range(3):
        assert torch.isfinite(scorer(batch)).all()
