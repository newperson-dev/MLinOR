"""L2I 的图神经网络版本：在 kNN 图上做边级消息传递，再对候选 move 打分。

为什么要它（有实测依据，不是"因为 GNN 时髦"）：

    用当前候选集（K=8、前瞻深度 2）做一次 oracle 实验 —— 每个状态都精准选"前瞻最优"，
    结果比传统 2-opt 好 **1.14~1.33%**；而我们的 MLP 只兑现了 **0.13%**。
    说明候选集里还有 10 倍的空间，卡在"从 8 个手工标量里读不出结构信息"。

网络结构（每个状态构图一次）：

    节点 = 城市，特征 = [上一条巡回边, 下一条巡回边, kNN 平均距离, kNN 最近距离, 归一化位置]
    边   = kNN 无向边（+ 巡回边，打 is_tour 标记）
          边特征 = [距离/平均边长, 是否巡回边, 位置差/n]
    消息传递 = 2 层 edge-conditioned：m_{u→v} = MLP([h_u, h_v, e_uv])，按入度平均聚合
    打分 = MLP([h_a, h_b, h_c, h_d, e_cand])，其中 a,b,c,d 是该 move 涉及的两条边的四个端点

和 MLP 版本的唯一区别是"特征从哪来"：MLP 用我手工算的 8 个标量，GNN 从图结构里自己学。
训练/评估流程（`scripts/l2i/train.py`、`eval.py`、`src/l2i/search.py`）完全复用。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .moves import candidate_mask, knn_neighbors, tour_length, two_opt_deltas

NODE_FEATURES = 5
EDGE_FEATURES = 3
CAND_FEATURES = 5


def build_graph(dist: np.ndarray, tour: np.ndarray, k: int = 10) -> dict:
    """把一个搜索状态编码成图。

    Returns dict:
        ``node``  ``(n, NODE_FEATURES)`` 节点特征
        ``edge_index`` ``(2, E)`` 有向边（kNN 双向 + 巡回边双向）
        ``edge_attr``  ``(E, EDGE_FEATURES)`` 边特征
    """
    dist = np.asarray(dist, dtype=np.float64)
    tour = np.asarray(tour, dtype=np.int64)
    n = len(tour)
    scale = max(tour_length(dist, tour) / n, 1e-9)

    knn = knn_neighbors(dist, k)
    knn_d = dist[np.arange(n)[:, None], knn]                      # (n, k)

    prev_pos = np.roll(np.arange(n), 1)
    next_pos = np.roll(np.arange(n), -1)
    prev_edge = dist[tour, tour[prev_pos]] / scale
    next_edge = dist[tour, tour[next_pos]] / scale

    # 节点特征按"城市编号"排列（不是按巡回位置），这样卷积与巡回顺序无关。
    # 最后一个特征是"两个邻居之间的弦长"：短巡回边 + 长弦 = 尖锐绕路，旋转下不变。
    # 注意**不能**用绝对巡回位置（pos/n）：它随起点平移，会让模型依赖起点。
    chord = dist[tour[prev_pos], tour[next_pos]] / scale

    node = np.zeros((n, NODE_FEATURES), dtype=np.float32)
    node[tour, 0] = prev_edge
    node[tour, 1] = next_edge
    node[:, 2] = knn_d.mean(axis=1) / scale
    node[:, 3] = knn_d.min(axis=1) / scale
    node[tour, 4] = chord

    # 边特征里的"位置差"是相对量：tour 旋转后两端同时平移，差值不变
    pos_of_city = np.empty(n, dtype=np.float64)
    pos_of_city[tour] = np.arange(n)

    # 边：kNN 双向
    src = np.repeat(np.arange(n), knn.shape[1])
    dst = knn.ravel()
    is_tour = np.zeros(len(src), dtype=np.float32)

    # 再加巡回边（双向），并打标记
    t_src = np.concatenate([tour, tour])
    t_dst = np.concatenate([tour[next_pos], tour[prev_pos]])
    t_flag = np.ones(len(t_src), dtype=np.float32)

    all_src = np.concatenate([src, t_src])
    all_dst = np.concatenate([dst, t_dst])
    all_flag = np.concatenate([is_tour, t_flag])

    edge_index = np.stack([all_src, all_dst]).astype(np.int64)
    edge_attr = np.stack(
        [
            dist[all_src, all_dst] / scale,
            all_flag,
            np.abs(pos_of_city[all_src] - pos_of_city[all_dst]) / n,
        ],
        axis=1,
    ).astype(np.float32)

    return {'node': node, 'edge_index': edge_index, 'edge_attr': edge_attr}


def candidate_tensors(dist: np.ndarray, tour: np.ndarray, moves: np.ndarray) -> dict:
    """把候选 move 变成"四个端点编号 + 候选边特征"。"""
    dist = np.asarray(dist, dtype=np.float64)
    tour = np.asarray(tour, dtype=np.int64)
    moves = np.asarray(moves, dtype=np.int64).reshape(-1, 2)
    n = len(tour)
    scale = max(tour_length(dist, tour) / n, 1e-9)

    i, j = moves[:, 0], moves[:, 1]
    t = tour
    t_next = np.roll(t, -1)

    ordered = np.stack([t[i], t[j], t_next[i], t_next[j]], axis=1)   # (m, 4) 城市编号
    feats = np.stack(
        [
            dist[t[i], t[j]] / scale,
            dist[t_next[i], t_next[j]] / scale,
            dist[t[i], t_next[i]] / scale,
            dist[t[j], t_next[j]] / scale,
            (j - i) / n,
        ],
        axis=1,
    ).astype(np.float32)

    return {'nodes': ordered.astype(np.int64), 'feat': feats}


def merge_graphs(graphs: list[dict], cands: list[dict]) -> dict:
    """把一批状态拼成一张大图（torch_geometric 风格的 padding 拼接，不依赖 PyG）。"""
    node = torch.as_tensor(np.concatenate([g['node'] for g in graphs], axis=0), dtype=torch.float32)

    offsets, total = [], 0
    for g in graphs:
        offsets.append(total)
        total += g['node'].shape[0]

    edge_index = torch.as_tensor(
        np.concatenate([g['edge_index'] + off for g, off in zip(graphs, offsets)], axis=1),
        dtype=torch.long,
    )
    edge_attr = torch.as_tensor(
        np.concatenate([g['edge_attr'] for g in graphs], axis=0), dtype=torch.float32
    )

    cand_nodes = torch.as_tensor(
        np.concatenate([c['nodes'] + off for c, off in zip(cands, offsets)], axis=0),
        dtype=torch.long,
    )
    cand_feat = torch.as_tensor(
        np.concatenate([c['feat'] for c in cands], axis=0), dtype=torch.float32
    )

    return {
        'node': node,
        'edge_index': edge_index,
        'edge_attr': edge_attr,
        'cand_nodes': cand_nodes,
        'cand_feat': cand_feat,
        'lengths': [c['nodes'].shape[0] for c in cands],
    }


class EdgeGNN(nn.Module):
    """极简的边条件消息传递（不依赖 PyG）。

    每层：``m_uv = MLP([h_u, h_v, e_uv])``，按目标节点的入度取平均聚合，残差 + ReLU。
    2 层足以覆盖"候选 move 的四个端点周围两跳"的局部结构。
    """

    def __init__(self, node_dim: int = NODE_FEATURES, edge_dim: int = EDGE_FEATURES, hidden: int = 48) -> None:
        super().__init__()
        self.inp = nn.Linear(node_dim, hidden)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
        )

    def forward(self, node, edge_index, edge_attr):
        h = self.inp(node)
        src, dst = edge_index[0], edge_index[1]

        for _ in range(2):
            msg = self.edge_mlp(torch.cat([h[src], h[dst], edge_attr], dim=-1))
            agg = torch.zeros_like(h).index_add_(0, dst, msg)
            deg = torch.zeros(h.size(0), device=h.device).index_add_(
                0, dst, torch.ones(dst.size(0), device=h.device)
            )
            agg = agg / deg.clamp(min=1.0).unsqueeze(-1)
            h = h + self.node_mlp(torch.cat([h, agg], dim=-1)).relu()

        return h


class GNNScorer(nn.Module):
    """先跑 GNN 得到节点表示，再用候选 move 的四个端点 + 边特征打分。"""

    def __init__(self, hidden: int = 48, head_hidden: int = 64) -> None:
        super().__init__()
        self.gnn = EdgeGNN(hidden=hidden)
        self.head = nn.Sequential(
            nn.Linear(4 * hidden + CAND_FEATURES, head_hidden),
            nn.ReLU(),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, batch: dict) -> torch.Tensor:
        h = self.gnn(batch['node'], batch['edge_index'], batch['edge_attr'])
        ends = h[batch['cand_nodes']]                     # (m, 4, hidden)
        flat = torch.cat([ends.flatten(1), batch['cand_feat']], dim=-1)
        return self.head(flat).squeeze(-1)

    @torch.no_grad()
    def pick(self, batch: dict) -> int:
        """给定单个状态的 batch（batch_size=1），返回被选中的候选下标。

        注意：这里**必须**用 torch 推理（GNN 无法像 MLP 那样导出成 numpy），
        所以单步开销比分层的 MLP 版本高，评估时会如实体现在 ms/实例 上。
        """
        device = next(self.parameters()).device
        moved = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        scores = self.forward(moved)
        return int(torch.argmax(scores).item())


def state_payload(dist: np.ndarray, tour: np.ndarray, moves: np.ndarray, k: int = 10) -> dict:
    """一个状态 → (图, 候选) 的合并表示，供训练/推理直接使用。"""
    return {
        'graph': build_graph(dist, tour, k),
        'cand': candidate_tensors(dist, tour, moves),
    }
