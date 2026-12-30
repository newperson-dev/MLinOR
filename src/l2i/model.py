"""L2I 的候选 move 特征化 + 打分网络。

思路：2-opt 的每一步都有几十个"能改进"的候选 move，传统做法（best-improvement）只挑
**当前增益最大**的那个，是短视的。这里训练一个很小的网络，让它根据当前状态挑一个
"几步之后回看更好"的 move —— 标签由**短程前瞻**（lookahead）生成，网络学的就是
"用便宜的局部特征近似昂贵的前瞻"。

网络只有几万个参数、输入是 8 维手工特征，所以训练是**分钟级**而不是小时级 —— 这是
相对 L2C 最大的优势，也是本课题在 8 GB 单卡上的现实选择。

特征（全部除以当前平均边长，做到尺度无关）：

======================  ================================================
``delta``               该 move 的即时增益（越负越好）
``old1`` / ``old2``     被删掉的两条旧边
``new1`` / ``new2``     新接上的两条边
``min_new``             两条新边里较短的那条
``span``                反转区间长度 ``(j-i)/n``
``delta_rank``          该 move 在候选中的增益名次（0 最好）
======================  ================================================
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .moves import apply_two_opt, best_move, tour_length

FEATURE_NAMES = ['delta', 'old1', 'old2', 'new1', 'new2', 'min_new', 'span', 'delta_rank']
NUM_FEATURES = len(FEATURE_NAMES)


def candidate_features(dist: np.ndarray, tour: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """把候选 move 变成 ``(m, 8)`` 的特征矩阵。

    所有长度都除以"当前回路的平均边长"，这样 n=20 和 n=100 的实例可以共用同一个网络。
    """
    dist = np.asarray(dist, dtype=np.float64)
    tour = np.asarray(tour, dtype=np.int64)
    moves = np.asarray(moves, dtype=np.int64).reshape(-1, 2)

    n = len(tour)
    scale = max(tour_length(dist, tour) / n, 1e-9)

    i = moves[:, 0]
    j = moves[:, 1]
    t = tour
    t_next = np.roll(t, -1)

    old1 = dist[t[i], t_next[i]]
    old2 = dist[t[j], t_next[j]]
    new1 = dist[t[i], t[j]]
    new2 = dist[t_next[i], t_next[j]]
    delta = new1 + new2 - old1 - old2

    # 增益名次：按 delta 升序的排名，归一化到 [0, 1]
    order = np.argsort(np.argsort(delta, kind='stable'), kind='stable')
    rank = order / max(len(delta) - 1, 1)

    feats = np.stack(
        [
            delta / scale,
            old1 / scale,
            old2 / scale,
            new1 / scale,
            new2 / scale,
            np.minimum(new1, new2) / scale,
            (j - i) / n,
            rank,
        ],
        axis=1,
    )
    return feats.astype(np.float32)


def lookahead_costs(
    dist: np.ndarray,
    tour: np.ndarray,
    moves: np.ndarray,
    depth: int = 2,
    k: int = 10,
) -> np.ndarray:
    """前瞻专家：对每个候选 move 执行后再走 ``depth`` 步 best-improvement，返回最终代价。

    这是训练标签的来源。``depth=0`` 时退化为"即时增益"（即传统 2-opt 的准则）。
    """
    costs = np.empty(len(moves), dtype=np.float64)

    for idx, (i, j) in enumerate(moves):
        candidate = apply_two_opt(tour, int(i), int(j))
        for _ in range(int(depth)):
            move, _delta = best_move(dist, candidate, k=k)
            if move is None:
                break
            candidate = apply_two_opt(candidate, *move)
        costs[idx] = tour_length(dist, candidate)

    return costs


class MoveScorer(nn.Module):
    """把候选 move 的特征映射成一个分数（越大越优先）。

    结构刻意做小：``Linear(8→h) → ReLU → Linear(h→h) → ReLU → Linear(h→1)``。
    h=64 时约 4.7k 参数，配合几千个状态就能训出可用策略。
    """

    def __init__(self, in_dim: int = NUM_FEATURES, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """``(m, F)`` → ``(m,)`` 的分数。"""
        return self.net(features).squeeze(-1)

    @torch.no_grad()
    def pick(self, features: np.ndarray) -> int:
        """给定候选特征，返回被选中候选的下标。"""
        device = next(self.parameters()).device
        x = torch.as_tensor(features, dtype=torch.float32, device=device)
        return int(torch.argmax(self.forward(x)).item())

    def export_numpy(self) -> dict:
        """把权重导出成 numpy，供 :class:`NumpyScorer` 做零开销推理。"""
        params = [p.detach().cpu().numpy().astype(np.float64) for p in self.net.parameters()]
        return {
            'w1': params[0], 'b1': params[1],
            'w2': params[2], 'b2': params[3],
            'w3': params[4], 'b3': params[5],
        }


class NumpyScorer:
    """用纯 numpy 跑同样的小 MLP。

    为什么需要它：L2I 每个 move 都要打一次分，如果用 torch 推理，**每次调用的固定开销
    （约 1~1.5 ms）会比"算一遍 2-opt 增益"（n=100 时约 0.3 ms）还大**，直接毁掉
    "同推理时间对比"的意义。8 维输入的两层 MLP 在 numpy 里只要几十微秒。

    接口与 :class:`MoveScorer` 一致：只需要 ``pick(features) -> int``。
    """

    def __init__(self, weights: dict) -> None:
        self.w1 = np.asarray(weights['w1'], dtype=np.float64)
        self.b1 = np.asarray(weights['b1'], dtype=np.float64).ravel()
        self.w2 = np.asarray(weights['w2'], dtype=np.float64)
        self.b2 = np.asarray(weights['b2'], dtype=np.float64).ravel()
        self.w3 = np.asarray(weights['w3'], dtype=np.float64)
        self.b3 = np.asarray(weights['b3'], dtype=np.float64).ravel()

    def scores(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        h = np.maximum(x @ self.w1.T + self.b1, 0.0)
        h = np.maximum(h @ self.w2.T + self.b2, 0.0)
        return (h @ self.w3.T + self.b3).ravel()

    def pick(self, features: np.ndarray) -> int:
        return int(np.argmax(self.scores(features)))
