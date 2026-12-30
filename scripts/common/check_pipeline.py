"""在**极小规模**上把整条流程跑一遍，用来确认"管线是通的"。

    配置 → 生成/加载实例 → 多个方法求解 → 统一从 dist 算 cost → 汇总表 → 落 csv

规矩：任何新代码先在这个脚本 + `configs/smoke.yaml` 下跑通（几十秒），
再把 `--config` 换成 `configs/tsp20.yaml` / `configs/tsp100.yaml`，代码一行不改。

用法：
    python -m scripts.check_pipeline --config configs/smoke.yaml
    python -m scripts.check_pipeline --config configs/tsp20.yaml --methods two_opt,lkh
    python -m scripts.check_pipeline --config configs/smoke.yaml eval.num_instances=10

输出：
    终端表格（平均 cost / gap / 耗时）
    results/<配置名>_check.csv
    results/<配置名>_check.config.yaml   （本次实际生效的配置，便于复现）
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

from src.baselines.classic import BASELINES, solve_baseline  # noqa: E402
from src.baselines.solvers import cp_sat_solve, lkh_solve  # noqa: E402
from src.config import load_config, save_config  # noqa: E402
from src.data.distance import TSPInstance, make_provider  # noqa: E402
from src.data.instances import make_eval_set  # noqa: E402

ALL_METHODS = ['random', 'nearest_neighbor', 'greedy_insertion', 'two_opt', 'lkh', 'cp_sat']
MATRIX_PROVIDERS = ('explicit', 'road')


def _build_instances(cfg) -> list[TSPInstance]:
    """按配置造实例。矩阵类 provider 直接从一个矩阵造一个实例，不走坐标生成。"""
    name = cfg.distance.name

    if name in MATRIX_PROVIDERS:
        provider = make_provider(cfg.distance)
        return [TSPInstance(dist=provider.build(), name=f'{name}')]

    tag = (
        f'n{cfg.instance.n}_{cfg.instance.distribution}_{name}'
        f'_seed{cfg.seed}_m{cfg.eval.num_instances}'
        f'{"_int" if cfg.instance.integer else ""}'
    )
    cache_path = ROOT / cfg.paths.cache / f'{tag}.npz'

    return make_eval_set(
        dist_spec=cfg.distance,
        n=cfg.instance.n,
        num=cfg.eval.num_instances,
        seed=cfg.seed,
        distribution=cfg.instance.distribution,
        integer=cfg.instance.integer,
        span=cfg.instance.span,
        cache_path=cache_path,
        **cfg.instance.gen_params,
    )


def _run_method(name: str, instance: TSPInstance, seed: int) -> np.ndarray:
    if name == 'lkh':
        return lkh_solve(instance.dist)
    if name == 'cp_sat':
        return cp_sat_solve(instance.dist)
    return solve_baseline(name, instance.dist, seed=seed)


def _format_table(rows: list[dict], n: int, num: int) -> str:
    header = f'{"method":<18}{"mean_cost":>13}{"gap%":>9}{"ms/inst":>10}{"feasible":>10}'
    lines = [
        '',
        f'n = {n}   instances = {num}   gap 相对参照解（越低越好）',
        '-' * len(header),
        header,
        '-' * len(header),
    ]
    for row in rows:
        lines.append(
            f'{row["method"]:<18}{row["mean_cost"]:>13.3f}{row["gap"]:>9.3f}'
            f'{row["ms_per_instance"]:>10.1f}{row["feasible"]:>10}'
        )
    lines.append('-' * len(header))
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='极小规模端到端流程检查')
    ap.add_argument('--config', default='configs/smoke.yaml', help='配置文件路径')
    ap.add_argument('--methods', default='', help='逗号分隔的方法名，默认全部')
    ap.add_argument('--no-save', action='store_true', help='不写 csv')
    args, overrides = ap.parse_known_args(argv)

    cfg = load_config(args.config, overrides)

    requested = [m.strip() for m in args.methods.split(',') if m.strip()] or ALL_METHODS
    unknown = [m for m in requested if m not in ALL_METHODS]
    if unknown:
        print(f'[error] 未知方法 {unknown}，可用: {ALL_METHODS}')
        return 2

    print(f'# config   : {cfg.meta.source}')
    if overrides:
        print(f'# overrides: {overrides}')
    print(f'# distance : {cfg.distance.name}')
    print(f'# n        : {cfg.instance.n}')

    instances = _build_instances(cfg)
    n = instances[0].n
    print(f'# instances: {len(instances)} 个，n = {n}')

    # cp_sat 只在小规模上跑，否则太慢
    methods = []
    for name in requested:
        if name == 'cp_sat' and n > 20:
            print(f'[skip] cp_sat：n={n} > 20，精确解太慢')
            continue
        methods.append(name)

    results: dict[str, dict] = {}
    for name in methods:
        costs, elapsed = [], 0.0
        feasible = 0
        for idx, inst in enumerate(instances):
            start = time.perf_counter()
            tour = _run_method(name, inst, seed=int(cfg.seed) + idx)
            elapsed += time.perf_counter() - start
            costs.append(inst.tour_cost(tour))
            feasible += 1

        results[name] = {
            'costs': np.asarray(costs, dtype=np.float64),
            'ms_per_instance': elapsed / len(instances) * 1000.0,
            'feasible': f'{feasible}/{len(instances)}',
        }

    # 参照解：优先 cp_sat（真最优），否则用所有方法里的最好值
    if 'cp_sat' in results:
        reference = results['cp_sat']['costs']
        reference_name = 'cp_sat(最优)'
    else:
        reference = np.min(np.stack([r['costs'] for r in results.values()]), axis=0)
        reference_name = 'best-of-methods'

    rows = []
    for name, res in results.items():
        gap = float(np.mean((res['costs'] - reference) / reference) * 100.0)
        rows.append(
            {
                'method': name,
                'mean_cost': float(res['costs'].mean()),
                'gap': gap,
                'ms_per_instance': res['ms_per_instance'],
                'feasible': res['feasible'],
            }
        )

    print(_format_table(rows, n, len(instances)))
    print(f'参照解: {reference_name}')

    if not args.no_save:
        out_dir = ROOT / cfg.paths.results
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(args.config).stem
        csv_path = out_dir / f'{stem}_check.csv'
        with open(csv_path, 'w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(
                fh, fieldnames=['method', 'mean_cost', 'gap', 'ms_per_instance', 'feasible']
            )
            writer.writeheader()
            writer.writerows(rows)
        save_config(cfg, out_dir / f'{stem}_check.config.yaml')
        print(f'已写入: {csv_path}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
