"""TSPLIB 公开算例上的评估：回应"数据要有出处"。

用法（先把 TSPLIB 文件放到 data/tsplib/）：

    python -m scripts.common.tsplib_eval
    python -m scripts.common.tsplib_eval --names kroA100,eil51,berlin52
    python -m scripts.common.tsplib_eval --no-model      # 只跑经典方法

会做的事：对每个实例跑 NN / 贪心插入 / 2-opt(单次) / 多起点 2-opt(anytime) / LKH /
L2C checkpoint / L2I checkpoint，报 **gap vs 公开最优值** 与推理时间。

L2C / L2I 的模型都是 n=100 训练的，用在其它规模上是**零样本**（值得单独说一句）。
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.anytime import anytime_two_opt
from src.baselines.classic import greedy_insertion, nearest_neighbor, two_opt
from src.baselines.solvers import lkh_solve
from src.data.tsplib import DEFAULT_SET, load_tsplib_set  # noqa: E402


def log(message: str = '') -> None:
    print(message, flush=True)


def _budget_points(args) -> list[float]:
    return [float(x) for x in str(args.budgets).split(',') if x.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='TSPLIB 公开算例评估')
    ap.add_argument('--dir', default='data/tsplib', help='TSPLIB 文件目录')
    ap.add_argument('--names', default='', help='逗号分隔；留空则用默认集合')
    ap.add_argument('--budgets', default='23,44,100', help='anytime 2-opt 的预算点（ms）')
    ap.add_argument('--l2c-ckpt', default='results/checkpoints/tsp100_l2c.pt')
    ap.add_argument('--l2i-ckpt', default='results/checkpoints/l2i_gnn_l2i.pt')
    ap.add_argument('--no-model', action='store_true')
    ap.add_argument('--out', default='results/tsplib_eval.csv')
    args = ap.parse_args(argv)

    names = [s.strip() for s in args.names.split(',') if s.strip()] or DEFAULT_SET
    instances = load_tsplib_set(ROOT / args.dir, names)

    budgets = _budget_points(args)
    log('=' * 82)
    log(f'TSPLIB 实例: {len(instances)} 个    目录: {ROOT / args.dir}')
    log(f'{"name":<10}{"n":>5}{"optimum":>10}')
    for inst in instances:
        log(f'{inst.name:<10}{inst.n:>5}{inst.optimum if inst.optimum else "-":>10}')
    log('=' * 82)

    rows: list[dict] = []

    def add(name: str, inst, method: str, cost: float, ms: float) -> None:
        opt = inst.optimum
        gap = (cost / opt - 1) * 100 if opt else float('nan')
        rows.append(
            {
                'instance': inst.name,
                'n': inst.n,
                'optimum': opt,
                'method': method,
                'cost': cost,
                'gap_pct': gap,
                'ms': ms,
            }
        )

    # ---- 经典方法 ----
    for inst in instances:
        dist = inst.dist

        for method, fn in (
            ('nearest_neighbor', lambda d: nearest_neighbor(d)),
            ('greedy_insertion', lambda d: greedy_insertion(d)),
            ('two_opt', lambda d: two_opt(d)),
        ):
            t0 = time.perf_counter()
            tour = fn(dist)
            ms = (time.perf_counter() - t0) * 1000.0
            cost = float(dist[tour, np.roll(tour, -1)].sum())
            add(inst.name, inst, method, cost, ms)

        # anytime 多起点：一次跑出曲线，按预算点取最好
        tour, curve = anytime_two_opt(dist, time_budget_ms=max(budgets) if budgets else 100.0)
        for budget in budgets:
            cost = float(dist[tour, np.roll(tour, -1)].sum())
            # 找到该预算内的 best
            best = curve[0]['best']
            for p in curve:
                if p['ms'] <= budget:
                    best = p['best']
                else:
                    break
            add(inst.name, inst, f'anytime_2opt@{budget:g}ms', best, budget)

        # LKH
        try:
            t0 = time.perf_counter()
            tour = lkh_solve(dist)
            ms = (time.perf_counter() - t0) * 1000.0
            cost = float(dist[tour, np.roll(tour, -1)].sum())
            add(inst.name, inst, 'lkh', cost, ms)
        except Exception as exc:  # noqa: BLE001
            log(f'[warn] {inst.name}: LKH 失败: {exc}')

    # ---- 模型：L2C (POMO) 与 L2I (GNN) ----
    if not args.no_model:
        import torch

        from src.l2c.am import TSPPolicy, load_policy_state
        from src.l2c.pomo import greedy_solve

        ckpt_path = ROOT / args.l2c_ckpt
        if ckpt_path.is_file():
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            kwargs = dict(ckpt.get('model') or {})
            policy = TSPPolicy(
                embed_dim=int(kwargs.get('embed_dim', 128)),
                num_heads=int(kwargs.get('num_heads', 8)),
                num_layers=int(kwargs.get('num_layers', 6)),
                ffn_dim=int(kwargs.get('ffn_dim', 512)),
                tanh_clip=float(kwargs.get('tanh_clip', 10.0)),
                decoder_heads=kwargs.get('decoder_heads'),
            )
            load_policy_state(policy, ckpt['state_dict'])
            policy.to(device).eval()

            for inst in instances:
                # 坐标归一化到 [0,1]（等比缩放 + 平移，保持几何形状）
                x = inst.coords.astype(np.float64)
                span = max(float(x.max() - x.min()), 1e-9)
                x_norm = (x - x.min()) / span

                coords = torch.as_tensor(x_norm[None], dtype=torch.float32, device=device)
                dist = torch.as_tensor(inst.dist[None], dtype=torch.float32, device=device)

                starts = min(inst.n, 100)
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = greedy_solve(policy, coords, dist, num_starts=starts)
                ms = (time.perf_counter() - t0) * 1000.0
                cost = float(inst.dist[out['tours'][0].cpu().numpy(), np.roll(out['tours'][0].cpu().numpy(), -1)].sum())
                add(inst.name, inst, f'pomo_{starts}starts', cost, ms)
        else:
            log(f'[warn] 找不到 L2C checkpoint: {ckpt_path}')

        # ---- L2I：GNN 选 move（零样本迁移；特征已做尺度归一化，可跨 n 使用）----
        l2i_path = ROOT / args.l2i_ckpt
        if l2i_path.is_file():
            from scripts.l2i.eval import _load_picker
            from src.l2i.search import run_scorer

            pick, ckpt2, _backend = _load_picker(l2i_path, device)
            k_l2i = int(ckpt2.get('k', 10))
            cand_l2i = int(ckpt2.get('candidates', 8))

            for inst in instances:
                start = nearest_neighbor(inst.dist)

                t0 = time.perf_counter()
                tour, _moves = run_scorer(
                    pick, inst.dist, start, k=k_l2i, candidates=cand_l2i
                )
                ms = (time.perf_counter() - t0) * 1000.0
                cost = float(inst.dist[tour, np.roll(tour, -1)].sum())
                add(inst.name, inst, 'l2i_gnn', cost, ms)

                t0 = time.perf_counter()
                tour, _moves = run_scorer(
                    pick, inst.dist, start, k=k_l2i, candidates=cand_l2i, max_moves=10
                )
                ms = (time.perf_counter() - t0) * 1000.0
                cost = float(inst.dist[tour, np.roll(tour, -1)].sum())
                add(inst.name, inst, 'l2i_gnn@10moves', cost, ms)
        else:
            log(f'[warn] 找不到 L2I checkpoint: {l2i_path}')

    log('')
    log(f'{"instance":<10}{"n":>5}{"opt":>8}{"method":<26}{"cost":>10}{"gap%":>8}{"ms":>10}')
    log('-' * 82)
    for row in rows:
        log(
            f'{row["instance"]:<10}{row["n"]:>5}{row["optimum"] or "-":>8}'
            f'{row["method"]:<26}{row["cost"]:>10.1f}{row["gap_pct"]:>8.2f}{row["ms"]:>10.2f}'
        )

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    log(f'已写入: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
