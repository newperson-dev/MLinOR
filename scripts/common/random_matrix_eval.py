"""随机距离矩阵评估：把"距离接口"真正用起来。

背景：我们一直说"距离可以换"，但到目前为止所有实验都是欧氏距离。
这里把两两距离画成**随机数**（对称、不满足三角不等式），看看整条链路是否真的只看矩阵：
    NN / 贪心插入 / 2-opt / anytime 2-opt / LKH 参照 / L2I(GNN) 零样本

L2C（POMO）跑不了：它的编码器吃的就是节点坐标，而矩阵实例没有坐标（这是设计上的边界）。
L2I 的所有特征都从距离矩阵算（kNN、tour 边长、弦长），所以可以直接迁移。

用法：
    python -m scripts.common.random_matrix_eval                  # 100 实例，不含 LKH（~30s）
    python -m scripts.common.random_matrix_eval --with-lkh       # 含 LKH（+~70s）
    python -m scripts.common.random_matrix_eval --instances 20 --with-lkh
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

from src.baselines.anytime import anytime_two_opt, cost_at_budget, tour_cost  # noqa: E402
from src.baselines.classic import greedy_insertion, nearest_neighbor, two_opt  # noqa: E402
from src.baselines.solvers import lkh_solve  # noqa: E402
from src.data.instances import random_matrix_instances  # noqa: E402
from src.utils import get_device  # noqa: E402


def log(message: str = '') -> None:
    print(message, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='随机距离矩阵上的统一评估')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--instances', type=int, default=100)
    ap.add_argument('--seed', type=int, default=777001)
    ap.add_argument('--budgets', default='23,44,100')
    ap.add_argument('--l2i-ckpt', default='results/checkpoints/l2i_gnn_l2i.pt')
    ap.add_argument('--with-lkh', action='store_true')
    args = ap.parse_args(argv)

    budgets = [float(b) for b in str(args.budgets).split(',') if b.strip()]
    instances = random_matrix_instances(n=int(args.n), num=int(args.instances), seed=int(args.seed))

    log('=' * 84)
    log(f'随机距离矩阵: n={args.n}  instances={args.instances}  seed={args.seed}')
    log(f'样本矩阵 0 的距离: 对角={instances[0].dist[0, 0]:.1f}  范围=[{instances[0].dist.min():.2f}, {instances[0].dist.max():.2f}]')
    log('POMO 跳过：矩阵实例没有坐标（L2C 的输入是节点特征）')
    log('=' * 84)

    per_method: dict[str, list[tuple[float, float]]] = {}

    def record(method: str, cost: float, ms: float) -> None:
        per_method.setdefault(method, []).append((float(cost), float(ms)))

    for inst in instances:
        d = inst.dist

        t0 = time.perf_counter()
        tour = nearest_neighbor(d)
        record('nearest_neighbor', tour_cost(d, tour), (time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        tour = greedy_insertion(d)
        record('greedy_insertion', tour_cost(d, tour), (time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        tour = two_opt(d)
        record('two_opt', tour_cost(d, tour), (time.perf_counter() - t0) * 1000)
    log('[done] 经典构造')

    for inst in instances:
        _tour, curve = anytime_two_opt(inst.dist, time_budget_ms=max(budgets))
        for b in budgets:
            record(f'anytime_2opt@{b:g}ms', cost_at_budget(curve, b), b)
    log(f'[done] anytime 2-opt @ {budgets}')

    if args.with_lkh:
        t0_all = time.perf_counter()
        for inst in instances:
            s = time.perf_counter()
            tour = lkh_solve(inst.dist)
            record('lkh', tour_cost(inst.dist, tour), (time.perf_counter() - s) * 1000)
        log(f'[done] LKH ({time.perf_counter() - t0_all:.1f}s)')

    l2i_path = ROOT / args.l2i_ckpt
    if l2i_path.is_file():
        from scripts.l2i.eval import _load_picker
        from src.l2i.search import run_scorer

        pick, ckpt, _backend = _load_picker(l2i_path, get_device('cuda'))
        k_l2i = int(ckpt.get('k', 10))
        cand_l2i = int(ckpt.get('candidates', 8))

        start0 = nearest_neighbor(instances[0].dist)
        run_scorer(pick, instances[0].dist, start0, k=k_l2i, candidates=cand_l2i, max_moves=2)

        for budget in (None, 10, 25):
            suffix = '' if budget is None else f'@{budget}'
            t0_all = time.perf_counter()
            for inst in instances:
                start = nearest_neighbor(inst.dist)
                s = time.perf_counter()
                tour, _moves = run_scorer(
                    pick, inst.dist, start, k=k_l2i, candidates=cand_l2i, max_moves=budget
                )
                record(f'l2i_gnn{suffix}', tour_cost(inst.dist, tour), (time.perf_counter() - s) * 1000)
            log(f'[done] l2i_gnn{suffix} ({time.perf_counter() - t0_all:.1f}s)')
    else:
        log(f'[warn] 缺 L2I checkpoint: {l2i_path}')

    # ---- 汇总 ----
    from scipy.stats import wilcoxon

    base_costs = np.array([c for c, _ in per_method['two_opt']])
    lkh_costs = np.array([c for c, _ in per_method['lkh']]) if 'lkh' in per_method else None

    summary = []
    for method, entries in per_method.items():
        costs = np.array([c for c, _ in entries])
        ms = np.array([t for _, t in entries])
        row = {
            'method': method,
            'mean_cost': float(costs.mean()),
            'ms_per_instance': float(ms.mean()),
            'gap_vs_lkh_pct': float((costs / lkh_costs - 1).mean() * 100) if lkh_costs is not None else '',
            'vs_2opt_pct': '',
            'wins_vs_2opt': '',
            'p_value': '',
        }
        if method != 'two_opt':
            diff = costs - base_costs
            row['vs_2opt_pct'] = float(diff.mean() / base_costs.mean() * 100)
            row['wins_vs_2opt'] = f'{int((diff < 0).sum())}/{len(diff)}'
            try:
                _stat, p = wilcoxon(costs, base_costs)
                row['p_value'] = float(p)
            except ValueError:
                row['p_value'] = float('nan')
        summary.append(row)

    log('')
    header = f'{"method":<22}{"mean_cost":>11}{"gap_LKH%":>10}{"vs_2opt%":>10}{"wins":>8}{"p":>9}{"ms":>10}'
    log(header)
    log('-' * len(header))
    for row in summary:
        gap = row['gap_vs_lkh_pct']
        vs = row['vs_2opt_pct']
        log(
            f'{row["method"]:<22}{row["mean_cost"]:>11.4f}'
            f'{(gap if gap != "" else float("nan")):>10.2f}'
            f'{(vs if vs != "" else float("nan")):>10.2f}'
            f'{(row["wins_vs_2opt"] if row["wins_vs_2opt"] != "" else "-"):>8}'
            f'{(row["p_value"] if row["p_value"] != "" else float("nan")):>9.3g}'
            f'{row["ms_per_instance"]:>10.2f}'
        )
    log('-' * len(header))

    out_dir = ROOT / 'results'
    per_path = out_dir / f'random_matrix_perinstance_seed{args.seed}.csv'
    sum_path = out_dir / f'random_matrix_summary_seed{args.seed}.csv'

    with open(per_path, 'w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=['method', 'instance', 'cost', 'ms'])
        writer.writeheader()
        for method, entries in per_method.items():
            for idx, (cost, ms) in enumerate(entries):
                writer.writerow({'method': method, 'instance': idx, 'cost': cost, 'ms': ms})

    with open(sum_path, 'w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    log(f'已写入: {per_path}')
    log(f'已写入: {sum_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
