"""我们自己的一组"算力不足"优化想法的快速验证（推理侧，不重训）。

想法 A：神经-经典混合（GNN 先走 k 步 "kick"，再用经典 2-opt 收尾到局部最优）
想法 B：多起点短程 L2I（把预算花在重启上而不是走长轨迹；短预算下模型兑现率更高）
想法 C：L2I 收敛后再补一遍经典 2-opt（候选集 K=8 的停滞不等于全邻域局部最优）

说明：全部是推理期的改动，不需要重训任何模型；同一批全新实例（seed 20261218）。

用法：
    python -m scripts.common.hybrid_eval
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

from src.baselines.classic import nearest_neighbor, two_opt  # noqa: E402
from src.data.instances import build_instances  # noqa: E402
from src.utils import get_device  # noqa: E402


def log(message: str = '') -> None:
    print(message, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='神经-经典混合的快速验证')
    ap.add_argument('--instances', type=int, default=100)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed', type=int, default=20261218)
    ap.add_argument('--ks', default='1,2,5,10,25')
    ap.add_argument('--restarts', default='2,4')
    ap.add_argument('--short-moves', type=int, default=10)
    ap.add_argument('--ckpt', default='results/checkpoints/l2i_gnn_l2i.pt')
    args = ap.parse_args(argv)

    ks = [int(x) for x in str(args.ks).split(',') if x.strip()]
    restarts_list = [int(x) for x in str(args.restarts).split(',') if x.strip()]

    ckpt_path = ROOT / args.ckpt
    if not ckpt_path.is_file():
        log(f'[error] 缺 checkpoint: {ckpt_path}')
        return 2

    from scripts.l2i.eval import _load_picker
    from src.l2i.search import run_scorer

    pick, ckpt, _backend = _load_picker(ckpt_path, get_device('cuda'))
    k_l2i = int(ckpt.get('k', 10))
    cand = int(ckpt.get('candidates', 8))

    instances = build_instances(n=int(args.n), num=int(args.instances), seed=int(args.seed))
    log('=' * 84)
    log(f'hybrid_eval: n={args.n} instances={len(instances)} seed={args.seed}')
    log(f'GNN k={k_l2i} candidates={cand}')
    log('=' * 84)

    per_method: dict[str, list[tuple[float, float]]] = {}

    def record(method: str, cost: float, ms: float) -> None:
        per_method.setdefault(method, []).append((float(cost), float(ms)))

    for inst in instances:
        d = inst.dist
        start = nearest_neighbor(d)

        # 基线：经典 2-opt
        t0 = time.perf_counter()
        tour = two_opt(d)
        record('two_opt', float(d[tour, np.roll(tour, -1)].sum()), (time.perf_counter() - t0) * 1000)

        # 想法 A：k 步 GNN + 经典 2-opt 收尾
        for k in ks:
            t0 = time.perf_counter()
            tour_k, _ = run_scorer(pick, d, start, k=k_l2i, candidates=cand, max_moves=k)
            tour_k = two_opt(d, tour_k)
            record(f'l2i@{k}+2opt', float(d[tour_k, np.roll(tour_k, -1)].sum()),
                   (time.perf_counter() - t0) * 1000)

        # 想法 C：GNN 跑满（其候选集内收敛）后再补经典 2-opt
        t0 = time.perf_counter()
        tour_full, _ = run_scorer(pick, d, start, k=k_l2i, candidates=cand)
        tour_ref = two_opt(d, tour_full)
        record('l2i_full+2opt', float(d[tour_ref, np.roll(tour_ref, -1)].sum()),
               (time.perf_counter() - t0) * 1000)

        # 想法 B：多起点短程 L2I（取最好）
        for m in restarts_list:
            t0 = time.perf_counter()
            best = None
            for r in range(m):
                s_tour = nearest_neighbor(d, start=r % len(d))
                t_short, _ = run_scorer(
                    pick, d, s_tour, k=k_l2i, candidates=cand, max_moves=args.short_moves
                )
                c = float(d[t_short, np.roll(t_short, -1)].sum())
                if best is None or c < best:
                    best = c
            record(f'l2i_ms{m}x{args.short_moves}', best, (time.perf_counter() - t0) * 1000)

    from scipy.stats import wilcoxon

    base = np.array([c for c, _ in per_method['two_opt']])
    rows = []
    for method, entries in per_method.items():
        costs = np.array([c for c, _ in entries])
        ms = np.array([t for _, t in entries])
        row = {'method': method, 'mean_cost': float(costs.mean()), 'ms_per_instance': float(ms.mean())}
        if method != 'two_opt':
            diff = costs - base
            row['vs_2opt_pct'] = float(diff.mean() / base.mean() * 100)
            row['wins_vs_2opt'] = f'{int((diff < 0).sum())}/{len(diff)}'
            try:
                _s, p = wilcoxon(costs, base)
                row['p_value'] = float(p)
            except ValueError:
                row['p_value'] = float('nan')
        else:
            row['vs_2opt_pct'] = ''
            row['wins_vs_2opt'] = ''
            row['p_value'] = ''
        rows.append(row)

    log('')
    header = f'{"method":<20}{"mean_cost":>11}{"vs_2opt%":>10}{"wins":>8}{"p":>10}{"ms":>10}'
    log(header)
    log('-' * len(header))
    for r in rows:
        log(
            f'{r["method"]:<20}{r["mean_cost"]:>11.4f}'
            f'{(r["vs_2opt_pct"] if r["vs_2opt_pct"] != "" else float("nan")):>10.2f}'
            f'{(r["wins_vs_2opt"] if r["wins_vs_2opt"] != "" else "-"):>8}'
            f'{(r["p_value"] if r["p_value"] != "" else float("nan")):>10.3g}'
            f'{r["ms_per_instance"]:>10.2f}'
        )
    log('-' * len(header))

    out = ROOT / 'results' / f'hybrid_summary_seed{args.seed}.csv'
    with open(out, 'w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    log(f'已写入: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
