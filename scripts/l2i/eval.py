"""L2I 评估：学习选 move vs 传统 best-improvement，**同步数 / 同推理时间**对比。

对比口径（按你的要求修正过）：

* 训练是**一次性离线成本**，不进表；
* 表里只给"单实例、从最近邻出发"的**推理时间**与质量；
* 额外给"相同 move 预算"下的质量 —— 因为两者搜索框架完全一样，只是选 move 的策略不同，
  所以这是最干净的对照。

用法：

    python -m scripts.l2i.eval --config configs/l2i_smoke.yaml
    python -m scripts.l2i.eval --config configs/l2i.yaml --instances 20
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.classic import nearest_neighbor, two_opt  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.instances import build_instances  # noqa: E402
from src.l2i.moves import tour_length  # noqa: E402
from src.l2i.model import MoveScorer, NumpyScorer  # noqa: E402
from src.l2i.search import run_best_improvement, run_scorer  # noqa: E402
from src.utils import describe_device, get_device, set_seed  # noqa: E402


def log(message: str = '') -> None:
    print(message, flush=True)


def _load_picker(path: Path, device, numpy_infer: bool = True):
    """按 checkpoint 里的 ``arch`` 造一个 ``pick(dist, tour, moves, k) -> 下标``。

    * ``mlp``：8 维手工特征 + 两层 MLP，权重可导出成 numpy（零 torch 开销）；
    * ``gnn``：kNN 图上做消息传递，必须用 torch 推理，单步开销更高。
    """
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    arch = str(ckpt.get('arch', 'mlp')).lower()

    if arch == 'gnn':
        from src.l2i.gnn import GNNScorer, merge_graphs, state_payload

        model = GNNScorer(
            hidden=int(ckpt.get('gnn_hidden', 48)),
            head_hidden=int(ckpt.get('head_hidden', 64)),
        )
        model.load_state_dict(ckpt['state_dict'])
        model.to(device).eval()

        def pick(dist, tour, moves, k):
            payload = state_payload(dist, tour, moves, k)
            batch = merge_graphs([payload['graph']], [payload['cand']])
            return model.pick(batch)

        return pick, ckpt, 'gnn(torch)'

    from src.l2i.model import NumpyScorer, candidate_features

    model = MoveScorer(hidden=int(ckpt.get('hidden', 64)))
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    if numpy_infer:
        # 逐 move 打分用 numpy 推理：省掉每步 1~1.5 ms 的 torch 调用开销，
        # 这样"学习选 move"的推理时间才和传统 2-opt 可比。
        scorer = NumpyScorer(model.export_numpy())
        backend = 'numpy'
    else:
        model.to(device)
        scorer = model
        backend = str(device)

    def pick(dist, tour, moves, k):
        return scorer.pick(candidate_features(dist, tour, moves))

    return pick, ckpt, backend


def _mean(values) -> float:
    return float(np.mean(values)) if len(values) else float('nan')


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='L2I 评估：学习选 move vs 传统 2-opt')
    ap.add_argument('--config', default='configs/l2i_smoke.yaml')
    ap.add_argument('--checkpoint', default='')
    ap.add_argument('--instances', type=int, default=0, help='0 表示用配置里的 eval_instances')
    ap.add_argument('--budgets', default='10,25', help='相同 move 预算的对比点')
    ap.add_argument('--tag', default='', help='给输出 csv 加后缀，避免 A/B 互相覆盖')
    ap.add_argument('--no-save', action='store_true')
    args, overrides = ap.parse_known_args(argv)

    cfg = load_config(args.config, overrides)
    set_seed(int(cfg.seed))
    device = get_device(cfg.device)

    stem = Path(args.config).stem
    ckpt_path = Path(args.checkpoint) if args.checkpoint else ROOT / 'results' / 'checkpoints' / f'{stem}_l2i.pt'
    if not ckpt_path.is_file():
        log(f'[error] checkpoint 不存在: {ckpt_path}（先跑 scripts.l2i.train）')
        return 2

    pick, ckpt, infer_backend = _load_picker(ckpt_path, device)
    ckpt_n = ckpt.get('n')
    ckpt_c = ckpt.get('candidates')
    n = int(cfg.l2i.n)
    k = int(cfg.l2i.k)
    candidates = int(cfg.l2i.candidates)
    num = int(args.instances or cfg.l2i.eval_instances)
    budgets = [int(b) for b in str(args.budgets).split(',') if b.strip()]

    instances = build_instances(
        dist_spec=cfg.distance,
        n=n,
        num=num,
        seed=int(cfg.seed) + 777,          # 与训练集不同
        distribution=cfg.instance.distribution,
        integer=bool(cfg.instance.integer),
        span=int(cfg.instance.span),
    )

    log('=' * 78)
    log(f'config     : {cfg.meta.source}')
    log(f'device     : {describe_device(device)}')
    log(f'checkpoint : {ckpt_path}  (n={ckpt_n}, candidates={ckpt_c})')
    log(f'推理后端   : {infer_backend}（numpy = MLP 导出权重、零 torch 开销；gnn = 每步都要跑图）')
    log(f'实例        : {num} 个，n={n}（seed={int(cfg.seed) + 777}，与训练集不同）')
    log('=' * 78)

    rows: list[dict] = []
    per_instance: dict[str, list[float]] = {}   # 配对检验用

    # ---- 起点：最近邻；终点：各自跑到局部最优 ----
    nn_costs, full_bi_costs, full_learner_costs = [], [], []
    bi_ms, learner_ms = [], []
    bi_moves, learner_moves = [], []

    for inst in instances:
        start = nearest_neighbor(inst.dist)
        nn_costs.append(tour_length(inst.dist, start))

        t0 = time.perf_counter()
        tour_bi, m_bi = run_best_improvement(inst.dist, start, k=k)
        bi_ms.append((time.perf_counter() - t0) * 1000.0)
        full_bi_costs.append(tour_length(inst.dist, tour_bi))
        bi_moves.append(m_bi)

        t0 = time.perf_counter()
        tour_ln, m_ln = run_scorer(pick, inst.dist, start, k=k, candidates=candidates)
        learner_ms.append((time.perf_counter() - t0) * 1000.0)
        full_learner_costs.append(tour_length(inst.dist, tour_ln))
        learner_moves.append(m_ln)

    per_instance['2opt_full'] = list(full_bi_costs)
    per_instance['l2i_full'] = list(full_learner_costs)

    rows.append({'method': 'nearest_neighbor', 'moves': 0, 'mean_cost': _mean(nn_costs),
                 'ms_per_instance': 0.0, 'note': '起点'})
    rows.append({'method': '2opt_best_improvement', 'moves': _mean(bi_moves),
                 'mean_cost': _mean(full_bi_costs), 'ms_per_instance': _mean(bi_ms), 'note': '跑到局部最优'})
    rows.append({'method': 'l2i_learned', 'moves': _mean(learner_moves),
                 'mean_cost': _mean(full_learner_costs), 'ms_per_instance': _mean(learner_ms),
                 'note': '跑到局部最优'})

    # ---- 相同 move 预算 ----
    for budget in budgets:
        bi_b, ln_b = [], []
        bi_t, ln_t = [], []
        for inst in instances:
            start = nearest_neighbor(inst.dist)

            t0 = time.perf_counter()
            tour_bi, _ = run_best_improvement(inst.dist, start, k=k, max_moves=budget)
            bi_t.append((time.perf_counter() - t0) * 1000.0)
            bi_b.append(tour_length(inst.dist, tour_bi))

            t0 = time.perf_counter()
            tour_ln, _ = run_scorer(pick, inst.dist, start, k=k, candidates=candidates, max_moves=budget)
            ln_t.append((time.perf_counter() - t0) * 1000.0)
            ln_b.append(tour_length(inst.dist, tour_ln))

        per_instance[f'2opt@{budget}'] = list(bi_b)
        per_instance[f'l2i@{budget}'] = list(ln_b)
        rows.append({'method': f'2opt_bi@{budget}', 'moves': budget, 'mean_cost': _mean(bi_b),
                     'ms_per_instance': _mean(bi_t), 'note': f'{budget} 步'})
        rows.append({'method': f'l2i_learned@{budget}', 'moves': budget, 'mean_cost': _mean(ln_b),
                     'ms_per_instance': _mean(ln_t), 'note': f'{budget} 步'})

    # ---- 参考：传统 2-opt 跑到局部最优（多起点不取小，单纯作为锚点） ----
    anchor = [tour_length(inst.dist, two_opt(inst.dist)) for inst in instances]

    base = _mean(nn_costs)
    header = f'{"method":<24}{"moves":>7}{"mean_cost":>12}{"vs_起点":>9}{"ms/inst":>10}   note'
    log('')
    log(header)
    log('-' * len(header))
    for row in rows:
        delta = (row['mean_cost'] / base - 1) * 100
        log(
            f'{row["method"]:<24}{row["moves"]:>7.1f}{row["mean_cost"]:>12.4f}'
            f'{delta:>8.2f}%{row["ms_per_instance"]:>10.2f}   {row["note"]}'
        )
    log('-' * len(header))
    log(f'参照：传统 2-opt（最近邻起点）跑到局部最优 = {_mean(anchor):.4f}')
    log('读法：比较 2opt_best_improvement 与 l2i_learned 两行 —— 搜索框架相同，只差"选哪个 move"。')

    # ---- 配对检验：同一批实例上逐对比较，避免被"实例难度差异"掩盖 ----
    try:
        from scipy.stats import wilcoxon

        log('')
        log('配对 Wilcoxon 检验（同一批实例，l2i 相对 2-opt，负值表示更好）：')
        for key in per_instance:
            if not key.startswith('l2i'):
                continue
            budget_key = key.replace('l2i', '2opt')
            if budget_key not in per_instance:
                continue
            a = np.asarray(per_instance[key], dtype=np.float64)
            b = np.asarray(per_instance[budget_key], dtype=np.float64)
            diff = a - b
            try:
                _stat, p_value = wilcoxon(a, b)
            except ValueError:
                p_value = float('nan')
            log(
                f'  {key:<12} mean_diff={diff.mean():+.4f} '
                f'({diff.mean() / b.mean() * 100:+.3f}%)  '
                f'胜 {int((diff < 0).sum())}/{len(diff)}  p={p_value:.3g}'
            )
    except ImportError:
        log('[warn] 没装 scipy，跳过配对检验')
    if not args.no_save:
        suffix = f'_{args.tag}' if args.tag else ''
        out = ROOT / 'results' / f'eval_{stem}{suffix}.csv'
        with open(out, 'w', encoding='utf-8', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=['method', 'moves', 'mean_cost', 'ms_per_instance', 'note'])
            writer.writeheader()
            writer.writerows(rows)
        log(f'已写入: {out}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
