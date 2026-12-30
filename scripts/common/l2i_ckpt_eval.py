"""在一个 L2I checkpoint 上做"全新测试集"评估（seed 20261218，100 实例）。

和统一补充实验保持同一批实例、同一套对照（单起点 2-opt），用于比较新训练的
L2I 变体（random_phase / hard_mining）是否真的有改进。

用法：
    python -m scripts.common.l2i_ckpt_eval --ckpt results/checkpoints/l2i_gnn_l2i.pt --tag base
    python -m scripts.common.l2i_ckpt_eval --ckpt results/checkpoints/l2i_gnn_phase_l2i.pt --tag phase
    python -m scripts.common.l2i_ckpt_eval --ckpt results/checkpoints/l2i_gnn_gnn_hard_l2i.pt --tag hard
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
from src.l2i.search import run_scorer  # noqa: E402
from src.utils import get_device  # noqa: E402


def log(message: str = '') -> None:
    print(message, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='L2I checkpoint 在新测试集上的评估')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tag', default='')
    ap.add_argument('--instances', type=int, default=100)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed', type=int, default=20261218)
    ap.add_argument('--budgets', default='10,25')
    args = ap.parse_args(argv)

    import torch

    from scripts.l2i.eval import _load_picker

    ckpt_path = ROOT / args.ckpt
    if not ckpt_path.is_file():
        log(f'[error] 找不到 checkpoint: {ckpt_path}')
        return 2

    pick, ckpt, backend = _load_picker(ckpt_path, get_device('cuda'))
    k = int(ckpt.get('k', 10))
    candidates = int(ckpt.get('candidates', 8))
    budgets = [None] + [int(x) for x in str(args.budgets).split(',') if x.strip()]

    instances = build_instances(n=int(args.n), num=int(args.instances), seed=int(args.seed))
    log('=' * 84)
    log(f'l2i_ckpt_eval  ckpt={args.ckpt}  arch={ckpt.get("arch")}  backend={backend}')
    log(f'n={args.n} instances={args.instances} seed={args.seed}  k={k} candidates={candidates}')
    log('=' * 84)

    from scipy.stats import wilcoxon

    n_inst = len(instances)
    rows = []
    per_instance: dict[str, np.ndarray] = {}

    # 基线：经典 2-opt
    base_costs = np.zeros(n_inst)
    base_ms = np.zeros(n_inst)
    for i, inst in enumerate(instances):
        t0 = time.perf_counter()
        tour = two_opt(inst.dist)
        base_ms[i] = (time.perf_counter() - t0) * 1000
        base_costs[i] = float(inst.dist[tour, np.roll(tour, -1)].sum())
    per_instance['two_opt'] = base_costs
    rows.append({'method': 'two_opt', 'mean_cost': float(base_costs.mean()),
                 'ms_per_instance': float(base_ms.mean()), 'vs_2opt_pct': '', 'wins': '',
                 'p_value': ''})

    for budget in budgets:
        label = 'l2i_full' if budget is None else f'l2i@{budget}'
        costs = np.zeros(n_inst)
        ms = np.zeros(n_inst)
        for i, inst in enumerate(instances):
            start = nearest_neighbor(inst.dist)
            t0 = time.perf_counter()
            tour, _ = run_scorer(pick, inst.dist, start, k=k, candidates=candidates, max_moves=budget)
            ms[i] = (time.perf_counter() - t0) * 1000
            costs[i] = float(inst.dist[tour, np.roll(tour, -1)].sum())
        per_instance[label] = costs

        diff = costs - base_costs
        try:
            _s, p = wilcoxon(costs, base_costs)
        except ValueError:
            p = float('nan')
        rows.append({
            'method': label,
            'mean_cost': float(costs.mean()),
            'ms_per_instance': float(ms.mean()),
            'vs_2opt_pct': float(diff.mean() / base_costs.mean() * 100),
            'wins': f'{int((diff < 0).sum())}/{n_inst}',
            'p_value': float(p),
        })

    header = f'{"method":<14}{"mean_cost":>11}{"ms":>10}{"vs_2opt%":>10}{"wins":>8}{"p":>10}'
    log(header)
    log('-' * len(header))
    for r in rows:
        log(
            f'{r["method"]:<14}{r["mean_cost"]:>11.4f}{r["ms_per_instance"]:>10.2f}'
            f'{(r["vs_2opt_pct"] if r["vs_2opt_pct"] != "" else float("nan")):>10.2f}'
            f'{(r["wins"] if r["wins"] != "" else "-"):>8}'
            f'{(r["p_value"] if r["p_value"] != "" else float("nan")):>10.3g}'
        )

    tag = args.tag or ckpt_path.stem
    out = ROOT / 'results' / f'l2i_ckpt_{tag}_seed{args.seed}.csv'
    with open(out, 'w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    log(f'已写入: {out}')

    # 逐实例结果（方便拿新模型和旧模型做配对检验）
    per_out = ROOT / 'results' / f'l2i_ckpt_{tag}_perinstance_seed{args.seed}.csv'
    with open(per_out, 'w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=['instance'] + list(per_instance.keys()))
        writer.writeheader()
        for i in range(n_inst):
            writer.writerow({'instance': i, **{key: float(vals[i]) for key, vals in per_instance.items()}})
    log(f'已写入: {per_out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
