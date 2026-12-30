"""评估一个已训练的 checkpoint：多起点 / 2-opt / 两者组合，直接和参照解对比。

回答三个问题（对应 dsh/05-优化计划.md 的 L0 诊断）：

    1. 单独的 2-opt 在 n=100 上是多少 —— 这是"神经方法必须超过"的线
    2. POMO 换更多起点（16 → 32/64/100）能涨多少 —— 判断"起点少"是不是主因
    3. 神经解再走一遍 2-opt 能到多少 —— 看两者互补性（SGBS 的极简版）

用法：

    # 默认：n=100、20 个实例（与 LKH 参照同批）、起点 16/32/64/100
    python -m scripts.eval_checkpoint --config configs/tsp100.yaml

    # 只要基线，不加载模型
    python -m scripts.eval_checkpoint --config configs/tsp100.yaml --starts none

结果默认写到 results/eval_<checkpoint 名>.csv，并打印成表。

注意：实例是从 `scripts.check_pipeline._build_instances` 来的，**和生成 LKH 参照时用的
是同一批实例**（同一个缓存 npz），所以 gap 才是同口径可比的。
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common.check_pipeline import _build_instances  # noqa: E402
from src.baselines.classic import two_opt  # noqa: E402
from src.config import load_config  # noqa: E402
from src.l2c.am import TSPPolicy, load_policy_state  # noqa: E402
from src.l2c.pomo import greedy_solve  # noqa: E402
from src.utils import describe_device, get_device  # noqa: E402


def log(message: str = '') -> None:
    print(message, flush=True)


def _tour_cost(dist: np.ndarray, tour: np.ndarray) -> float:
    tour = np.asarray(tour, dtype=np.int64)
    return float(dist[tour, np.roll(tour, -1)].sum())


def _load_reference(stem: str) -> tuple[float | None, dict]:
    """从 results/<stem>_check.csv 读 LKH 参照，并带回**它当时用的实例集参数**。

    参照解的数值只对"同一批实例"成立。改 seed 或改实例数就会换掉测试集，
    此时旧参照必须作废 —— `results/<stem>_check.config.yaml` 里存了当时生效的配置，
    用它来校验，避免拿 A 批的参照去比 B 批的实例（这个坑真踩过）。
    """
    path = ROOT / 'results' / f'{stem}_check.csv'
    if not path.is_file():
        return None, {}

    value = None
    with open(path, encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            if row.get('method') == 'lkh':
                value = float(row['mean_cost'])
                break

    meta: dict = {}
    cfg_path = ROOT / 'results' / f'{stem}_check.config.yaml'
    if cfg_path.is_file():
        with open(cfg_path, encoding='utf-8') as fh:
            ref_cfg = yaml.safe_load(fh) or {}
        meta = {
            'seed': (ref_cfg.get('seed')),
            'n': ((ref_cfg.get('instance') or {}).get('n')),
            'num_instances': ((ref_cfg.get('eval') or {}).get('num_instances')),
        }
    return value, meta


def _load_policy(checkpoint: Path, device):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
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
    return policy, ckpt


def _eval_starts(
    policy, coords_np, dist_np, starts: int, device, batch: int, augment: int = 1
) -> tuple[np.ndarray, np.ndarray, float]:
    """多起点贪心（可叠加 D4 实例增强），返回 (每实例最好 cost, 最好 tour, ms/实例)。"""
    costs: list[float] = []
    tours: list[np.ndarray] = []

    # warmup：第一次调用含 CUDA 上下文/算子编译开销，必须排除在计时外
    warm = min(batch, len(dist_np))
    with torch.no_grad():
        greedy_solve(
            policy,
            torch.as_tensor(coords_np[:warm], device=device),
            torch.as_tensor(dist_np[:warm], device=device),
            num_starts=starts,
            augment=augment,
        )
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for i in range(0, len(dist_np), batch):
        coords = torch.as_tensor(coords_np[i : i + batch], device=device)
        dist = torch.as_tensor(dist_np[i : i + batch], device=device)
        with torch.no_grad():
            out = greedy_solve(policy, coords, dist, num_starts=starts, augment=augment)
        for k, tour in enumerate(out['tours'].cpu().numpy()):
            tours.append(tour)
            costs.append(_tour_cost(dist_np[i + k], tour))
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / len(dist_np) * 1000.0
    return np.asarray(costs), np.asarray(tours), elapsed


def _format(rows: list[dict], ref: float | None) -> str:
    head = f'{"method":<22}{"mean_cost":>11}{"gap_vs_lkh":>12}{"gap_vs_2opt":>12}{"ms/inst":>10}'
    lines = ['', head, '-' * len(head)]
    base = next((r['mean_cost'] for r in rows if r['method'] == 'two_opt'), None)
    for row in rows:
        g_lkh = f'{(row["mean_cost"] / ref - 1) * 100:>11.2f}%' if ref else f'{"-":>12}'
        g_2o = f'{(row["mean_cost"] / base - 1) * 100:>11.2f}%' if base else f'{"-":>12}'
        lines.append(
            f'{row["method"]:<22}{row["mean_cost"]:>11.4f}{g_lkh}{g_2o}{row["ms"]:>10.2f}'
        )
    lines.append('-' * len(head))
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='评估 checkpoint：多起点 / 2-opt / 组合')
    ap.add_argument('--config', default='configs/tsp100.yaml')
    ap.add_argument('--checkpoint', default='', help='默认 results/checkpoints/<config名>_l2c.pt')
    ap.add_argument('--num-instances', type=int, default=20, help='要跟 LKH 参照同批，默认 20')
    ap.add_argument('--starts', default='16,32,64,100', help='逗号分隔；写 none 表示不跑模型')
    ap.add_argument('--augment', default='1', help='逗号分隔的 D4 增强数（1/8），如 1,8')
    ap.add_argument('--batch', type=int, default=8, help='评估时的批大小（控制显存）')
    ap.add_argument('--lkh-ref', type=float, default=None, help='手动指定参照解；留空则从 results 读')
    ap.add_argument('--no-save', action='store_true')
    args, overrides = ap.parse_known_args(argv)

    cfg = load_config(args.config, overrides)
    stem = Path(args.config).stem
    device = get_device(cfg.device)

    ckpt_path = Path(args.checkpoint) if args.checkpoint else ROOT / 'results' / 'checkpoints' / f'{stem}_l2c.pt'
    use_model = args.starts.strip().lower() not in ('none', '0', '')

    # ---- 实例：与 LKH 参照同批（复用 check_pipeline 的缓存与命名规则）----
    cfg.eval['num_instances'] = int(args.num_instances)
    instances = _build_instances(cfg)
    n = instances[0].n
    coords_np = np.stack([inst.coords for inst in instances]).astype(np.float32)
    dist_np = np.stack([inst.dist for inst in instances]).astype(np.float32)

    ref, ref_meta = _load_reference(stem)
    if args.lkh_ref is not None:
        ref = args.lkh_ref
    elif ref is not None and ref_meta:
        # 参照只对"同一批实例"成立：seed / n / 实例数任一不同就作废
        mismatch = [
            f'{key}={ref_meta.get(key)}（当前 {val}）'
            for key, val in (
                ('seed', cfg.seed),
                ('n', cfg.instance.n),
                ('num_instances', cfg.eval.num_instances),
            )
            if ref_meta.get(key) is not None and int(ref_meta[key]) != int(val)
        ]
        if mismatch:
            log('[warn] LKH 参照与当前实例集不一致，gap_vs_lkh 不可信，已置空：' + '；'.join(mismatch))
            log('       请重跑：python -m scripts.common.check_pipeline --config '
                f'{args.config} --methods lkh eval.num_instances={args.num_instances}')
            ref = None

    log('=' * 78)
    log(f'config      : {cfg.meta.source}')
    log(f'device      : {describe_device(device)}')
    log(f'实例         : {len(instances)} 个，n={n}')
    log(f'LKH 参照     : {f"{ref:.4f}" if ref else "未找到（gap_vs_lkh 将留空）"}')
    log(f'checkpoint  : {ckpt_path if use_model else "（不用模型）"}')
    log('=' * 78)

    rows: list[dict] = []

    # ---- 基线：2-opt ----
    t0 = time.perf_counter()
    opt_costs = [_tour_cost(inst.dist, two_opt(inst.dist)) for inst in instances]
    opt_ms = (time.perf_counter() - t0) / len(instances) * 1000.0
    rows.append({'method': 'two_opt', 'mean_cost': float(np.mean(opt_costs)), 'ms': opt_ms})
    log(f'[基线] 2-opt 完成  mean={np.mean(opt_costs):.4f}  {opt_ms:.2f} ms/实例')

    if use_model:
        if not ckpt_path.is_file():
            log(f'[error] checkpoint 不存在: {ckpt_path}')
            return 2
        policy, ckpt = _load_policy(ckpt_path, device)
        ckpt_n = int(ckpt.get('n', n))
        if ckpt_n != n:
            log(f'[warn] checkpoint 是 n={ckpt_n}，但实例是 n={n}，gap 不可比！')

        for text in [s.strip() for s in args.starts.split(',') if s.strip()]:
            starts = int(text)
            for aug_text in [s.strip() for s in args.augment.split(',') if s.strip()]:
                augment = int(aug_text)
                tag = f'starts_{starts}' + (f'_aug{augment}' if augment > 1 else '')

                costs, tours, ms = _eval_starts(
                    policy, coords_np, dist_np, starts, device, args.batch, augment=augment
                )
                rows.append({'method': f'pomo_{tag}', 'mean_cost': float(costs.mean()), 'ms': ms})
                log(f'[模型] {tag:<18} mean={costs.mean():.4f}  {ms:.2f} ms/实例')

                # 组合：神经解再做 2-opt
                t0 = time.perf_counter()
                refined = [
                    _tour_cost(inst.dist, two_opt(inst.dist, tours[i])) for i, inst in enumerate(instances)
                ]
                r_ms = (time.perf_counter() - t0) / len(instances) * 1000.0
                rows.append(
                    {'method': f'pomo_{tag}+2opt', 'mean_cost': float(np.mean(refined)), 'ms': ms + r_ms}
                )
                log(f'[组合] {tag:<18} + 2-opt mean={np.mean(refined):.4f}  {ms + r_ms:.2f} ms/实例')

    log(_format(rows, ref))
    log('读法：gap_vs_2opt < 0 才说明"神经方法打得过 2-opt"；gap_vs_lkh 是离天花板多远')
    log(f'参照解来源：{"LKH 同批实例" if ref else "无"}；2-opt 是本脚本现算的')

    if not args.no_save:
        out = ROOT / 'results' / f'eval_{stem}.csv'
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, 'w', encoding='utf-8', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=['method', 'mean_cost', 'ms'])
            writer.writeheader()
            writer.writerows(rows)
        log(f'已写入: {out}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
