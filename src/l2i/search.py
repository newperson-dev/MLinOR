"""L2I 的搜索循环：传统 best-improvement vs 学习选 move。

两个 runner 的**唯一区别**是"挑哪个候选 move"：

* ``run_best_improvement``：挑即时增益最大的（传统 2-opt）；
* ``run_scorer``：把候选特征喂给网络，挑网络打分最高的。

其余部分（候选集、步数上限、停止条件）完全一致，所以对比是干净的"同一件工具、
不同的选择策略"，也正是报告里要的口径：**同推理时间/同步数下谁的质量更好**。
"""

from __future__ import annotations

import numpy as np

from .moves import apply_two_opt, best_move, candidate_mask, enumerate_moves, tour_length, two_opt_deltas


def run_best_improvement(
    dist: np.ndarray,
    tour: np.ndarray,
    k: int = 10,
    max_moves: int | None = None,
) -> tuple[np.ndarray, int]:
    """传统 2-opt：每次挑增益最大的改进 move，直到局部最优或步数用尽。"""
    tour = np.asarray(tour, dtype=np.int64).copy()
    moves_used = 0

    while max_moves is None or moves_used < max_moves:
        move, delta = best_move(dist, tour, k=k)
        if move is None or delta >= 0:
            break
        tour = apply_two_opt(tour, *move)
        moves_used += 1

    return tour, moves_used


def run_scorer(
    pick,
    dist: np.ndarray,
    tour: np.ndarray,
    k: int = 10,
    candidates: int = 8,
    max_moves: int | None = None,
) -> tuple[np.ndarray, int]:
    """学习式：在"前 candidates 个改进 move"里挑 ``pick`` 选中的那个。

    ``pick`` 是可调用对象，签名 ``pick(dist, tour, moves) -> 下标``。
    这样 MLP 版（numpy 推理）和 GNN 版（torch 推理）可以共用同一套搜索循环，
    对比时只有"选哪个 move"不同，其余完全一致。
    """
    tour = np.asarray(tour, dtype=np.int64).copy()
    moves_used = 0

    while max_moves is None or moves_used < max_moves:
        moves, _deltas, _mask = enumerate_moves(
            dist, tour, k=k, top=candidates, only_improving=True
        )
        if len(moves) == 0:
            break

        chosen = 0 if len(moves) == 1 else int(pick(dist, tour, moves, k))

        tour = apply_two_opt(tour, int(moves[chosen, 0]), int(moves[chosen, 1]))
        moves_used += 1

    return tour, moves_used


def run_scorer_batched(
    model,
    dists: list[np.ndarray],
    tours: list[np.ndarray],
    k: int = 10,
    candidates: int = 8,
    max_moves: int | None = None,
) -> tuple[list[np.ndarray], list[int]]:
    """同时推进 B 个实例的 L2I 搜索：每一步把 B 张图合并成一张大图，只前向一次。

    语义与逐个调用 ``run_scorer`` 一致（同一个候选集、同样的"唯一候选直接采用"规则），
    区别只是把 B 次小前向换成一次大前向 —— 用来摊薄每步的 GPU 下发开销。
    需要直接拿到 ``GNNScorer`` 模型（不能用 numpy 的 MLP 版本）。
    """
    import torch

    from .gnn import merge_graphs, state_payload

    batch = len(dists)
    tours = [np.asarray(t, dtype=np.int64).copy() for t in tours]
    moves_used = [0] * batch
    done = [False] * batch
    device = next(model.parameters()).device

    while True:
        chosen: dict[int, int] = {}
        moves_cache: dict[int, np.ndarray] = {}
        graph_inst: list[int] = []
        graph_list: list[dict] = []
        cand_list: list[dict] = []
        lengths: list[int] = []
        any_active = False

        for b in range(batch):
            if done[b]:
                continue
            if max_moves is not None and moves_used[b] >= max_moves:
                done[b] = True
                continue
            moves, _deltas, _ = enumerate_moves(
                dists[b], tours[b], k=k, top=candidates, only_improving=True
            )
            if len(moves) == 0:
                done[b] = True
                continue
            any_active = True
            moves_cache[b] = moves
            if len(moves) == 1:
                chosen[b] = 0
                continue
            payload = state_payload(dists[b], tours[b], moves, k)
            graph_list.append(payload['graph'])
            cand_list.append(payload['cand'])
            lengths.append(len(moves))
            graph_inst.append(b)

        if not any_active:
            break

        if graph_inst:
            merged = merge_graphs(graph_list, cand_list)
            merged = {
                key: (val.to(device) if torch.is_tensor(val) else val)
                for key, val in merged.items()
            }
            with torch.no_grad():
                scores = model(merged)
            # 一次取回 CPU，再按长度切分 —— 避免每个实例一次 GPU→CPU 同步
            scores_np = scores.detach().float().cpu().numpy()
            offset = 0
            for b, length in zip(graph_inst, lengths):
                chosen[b] = int(np.argmax(scores_np[offset : offset + length]))
                offset += length

        for b, pick in chosen.items():
            moves = moves_cache[b]
            tours[b] = apply_two_opt(tours[b], int(moves[pick, 0]), int(moves[pick, 1]))
            moves_used[b] += 1

    return tours, moves_used


def trajectory_stats(dist: np.ndarray, tour: np.ndarray, k: int = 10) -> dict:
    """统计一个状态的可改进候选数量，用于诊断"候选集是否够用"。"""
    moves, deltas, _ = enumerate_moves(dist, tour, k=k, only_improving=True)
    return {
        'improving': int(len(moves)),
        'best_delta': float(deltas[0]) if len(deltas) else 0.0,
        'cost': tour_length(dist, tour),
    }
