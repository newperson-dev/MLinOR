"""统一补充实验：所有方法跑在**同一批全新实例**上。

为什么要单独做这个：
    之前 L2C 的评估用 20 实例（seed 1234），而 L2I 的评估用 100 实例（seed 2011）——
    两批实例不同，数字不能并排比较。而且 seed 1234 恰好和训练第一批的种子重合
    （`seed + global_step` 从 1234 起），有"训练见过了测试实例"的嫌疑。

本脚本用**全新种子**（默认 20261218，可改）生成 N 个 n=100 的实例，
把下面所有方法跑一遍，逐实例记录 cost 与耗时，最后做配对 Wilcoxon 检验。

方法清单：
    nearest_neighbor / greedy_insertion / two_opt（单起点 NN）
    anytime_2opt @ 23 / 44 / 100 ms      —— "给 2-opt 同样时间"的公平基线
    lkh                                    —— 参照解（可选，--with-lkh，约 1.5 分钟）
    pomo_16 / pomo_100                     —— L2C，多起点贪心
    pomo_100_aug8                          —— L2C + D4 8 重增强
    l2i_gnn / l2i_gnn@10 / l2i_gnn@25      —— L2I（GNN 打分）
    l2i_mlp_soft                           —— L2I（MLP + 软标签）

用法：
    python -m scripts.common.unified_eval                    # 100 实例，不含 LKH
    python -m scripts.common.unified_eval --with-lkh         # 含 LKH 参照（约 2 分钟）
    python -m scripts.common.unified_eval --instances 500 --with-lkh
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
from src.config import load_config  # noqa: E402
from src.data.instances import build_instances  # noqa: E402
from src.utils import get_device, set_seed  # noqa: E402


def log(message: str = '') -> None:
    print(message, flush=True)


def _load_pomo(path: Path, device):
    import torch
    from src.l2c.am import TSPPolicy, load_policy_state

    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    kw = dict(ckpt.get('model') or {})
    policy = TSPPolicy(
        embed_dim=int(kw.get('embed_dim', 128)),
        num_heads=int(kw.get('num_heads', 8)),
        num_layers=int(kw.get('num_layers', 6)),
        ffn_dim=int(kw.get('ffn_dim', 512)),
        tanh_clip=float(kw.get('tanh_clip', 10.0)),
        decoder_heads=kw.get('decoder_heads'),
    )
    load_policy_state(policy, ckpt['state_dict'])
    policy.to(device).eval()
    return policy


def _load_l2i(ckpt_path: Path, device):
    from scripts.l2i.eval import _load_picker

    pick, ckpt, _backend = _load_picker(ckpt_path, device)
    return pick, int(ckpt.get('k', 10)), int(ckpt.get('candidates', 8))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='统一补充实验：同一批实例上对比所有方法')
    ap.add_argument('--config', default='configs/tsp100.yaml')
    ap.add_argument('--instances', type=int, default=100)
    ap.add_argument('--n', type=int, default=0, help='0 = 用配置里的 n')
    ap.add_argument('--seed', type=int, default=20261218, help='全新测试种子（不要用 1234）')
    ap.add_argument('--budgets', default='23,44,100', help='anytime 2-opt 预算点(ms)')
    ap.add_argument('--pomo-ckpt', default='results/checkpoints/tsp100_l2c.pt')
    ap.add_argument('--l2i-ckpt', default='results/checkpoints/l2i_gnn_l2i.pt')
    ap.add_argument('--l2i-mlp-ckpt', default='results/checkpoints/l2i_soft_l2i.pt')
    ap.add_argument('--with-lkh', action='store_true')
    ap.add_argument('--no-save', action='store_true')
    args, overrides = ap.parse_known_args(argv)

    cfg = load_config(args.config, overrides)
    set_seed(int(args.seed))
    n = int(args.n or cfg.instance.n)
    budgets = [float(b) for b in str(args.budgets).split(',') if b.strip()]

    import torch

    device = get_device(cfg.device)
    instances = build_instances(
        dist_spec=cfg.distance,
        n=n,
        num=int(args.instances),
        seed=int(args.seed),
        distribution=cfg.instance.distribution,
        integer=bool(cfg.instance.integer),
        span=int(cfg.instance.span),
    )
    log('=' * 84)
    log(f'统一补充实验： instances={len(instances)}  n={n}  seed={args.seed}'
        f'（全新，不与训练集重合）')
    log(f'device: {device}')
    log('=' * 84)

    # 逐实例结果： method -> list[(cost, ms)]
    per_method: dict[str, list[tuple[float, float]]] = {}

    def record(method: str, cost: float, ms: float) -> None:
        per_method.setdefault(method, []).append((float(cost), float(ms)))

    # ---------------- 经典构造 ----------------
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
    log('[done] 经典构造 (NN / greedy / 2-opt)')

    # ---------------- anytime 多起点 2-opt ----------------
    for inst in instances:
        d = inst.dist
        t0 = time.perf_counter()
        _tour, curve = anytime_two_opt(d, time_budget_ms=max(budgets))
        for b in budgets:
            record(f'anytime_2opt@{b:g}ms', cost_at_budget(curve, b), b)
    log(f'[done] anytime 2-opt @ {budgets}')

    # ---------------- LKH 参照 ----------------
    if args.with_lkh:
        t0 = time.perf_counter()
        for inst in instances:
            s = time.perf_counter()
            tour = lkh_solve(inst.dist)
            record('lkh', tour_cost(inst.dist, tour), (time.perf_counter() - s) * 1000)
        log(f'[done] LKH ({time.perf_counter() - t0:.1f}s)')

    # ---------------- L2C (POMO) ----------------
    pomo_path = ROOT / args.pomo_ckpt
    if pomo_path.is_file():
        from src.l2c.pomo import greedy_solve

        policy = _load_pomo(pomo_path, device)
        batch = 8

        # warmup（排除首次 CUDA 开销）
        c0 = torch.as_tensor(instances[0].coords[None], dtype=torch.float32, device=device)
        d0 = torch.as_tensor(instances[0].dist[None], dtype=torch.float32, device=device)
        with torch.no_grad():
            greedy_solve(policy, c0, d0, num_starts=min(n, 16), augment=1)

        for label, starts, augment in (
            ('pomo_16', min(n, 16), 1),
            ('pomo_100', min(n, 100), 1),
            ('pomo_100_aug8', min(n, 100), 8),
        ):
            tours_all: list[np.ndarray] = []
            pomo_ms: list[float] = []
            for i in range(0, len(instances), batch):
                chunk = instances[i : i + batch]
                coords = torch.as_tensor(
                    np.stack([c.coords for c in chunk]), dtype=torch.float32, device=device
                )
                dist = torch.as_tensor(
                    np.stack([c.dist for c in chunk]), dtype=torch.float32, device=device
                )
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = greedy_solve(policy, coords, dist, num_starts=starts, augment=augment)
                elapsed = (time.perf_counter() - t0) * 1000.0 / len(chunk)
                for k, inst in enumerate(chunk):
                    record(label, float(out['costs'][k].item()), elapsed)
                    tours_all.append(out['tours'][k].cpu().numpy())
                    pomo_ms.append(elapsed)

            # 神经解 + 2-opt 精修（耗时 = POMO 推理 + 精修，不能只记精修那段）
            if label in ('pomo_100', 'pomo_100_aug8'):
                for inst, tour, base_ms in zip(instances, tours_all, pomo_ms):
                    t0 = time.perf_counter()
                    refined = two_opt(inst.dist, tour)
                    record(f'{label}+2opt', tour_cost(inst.dist, refined),
                           base_ms + (time.perf_counter() - t0) * 1000.0)
                log(f'[done] {label}+2opt')
            log(f'[done] {label}')

        del policy
    else:
        log(f'[warn] 缺 POMO checkpoint: {pomo_path}')

    # ---------------- L2I ----------------
    for label, ckpt_name in (
        ('l2i_gnn', args.l2i_ckpt),
        ('l2i_mlp_soft', args.l2i_mlp_ckpt),
    ):
        path = ROOT / ckpt_name
        if not path.is_file():
            log(f'[warn] 缺 {label} checkpoint: {path}')
            continue
        from src.l2i.search import run_scorer

        pick, k_l2i, cand_l2i = _load_l2i(path, device)

        # warmup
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
                record(f'{label}{suffix}', tour_cost(inst.dist, tour), (time.perf_counter() - s) * 1000)
            log(f'[done] {label}{suffix} ({time.perf_counter() - t0_all:.1f}s)')

    # ---------------- 汇总 ----------------
    summary: list[dict] = []
    base = per_method.get('two_opt')
    base_costs = np.array([c for c, _ in base]) if base else None
    lkh_costs = np.array([c for c, _ in per_method['lkh']]) if 'lkh' in per_method else None

    from scipy.stats import wilcoxon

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
        if base_costs is not None and method != 'two_opt':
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
        log(
            f'{row["method"]:<22}{row["mean_cost"]:>11.4f}'
            f'{(row["gap_vs_lkh_pct"] if row["gap_vs_lkh_pct"] != "" else float("nan")):>10.2f}'
            f'{(row["vs_2opt_pct"] if row["vs_2opt_pct"] != "" else float("nan")):>10.2f}'
            f'{(row["wins_vs_2opt"] if row["wins_vs_2opt"] != "" else "-"):>8}'
            f'{(row["p_value"] if row["p_value"] != "" else float("nan")):>9.3g}'
            f'{row["ms_per_instance"]:>10.2f}'
        )
    log('-' * len(header))

    if not args.no_save:
        out_dir = ROOT / 'results'
        per_path = out_dir / f'unified_perinstance_seed{args.seed}.csv'
        sum_path = out_dir / f'unified_summary_seed{args.seed}.csv'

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
