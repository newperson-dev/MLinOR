"""批量推理验证：把 100 个实例的 L2I 搜索并成一组，每步只做一次 GNN 前向。

对比：
    serial  —— 逐实例 run_scorer（原来的做法）
    batched —— run_scorer_batched（同样的选择逻辑，只是把同一步的图合成一张大图）

两者应该给出**逐实例完全相同**的结果；只比较墙钟时间。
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

from src.baselines.classic import nearest_neighbor  # noqa: E402
from src.data.instances import build_instances  # noqa: E402
from src.l2i.search import run_scorer, run_scorer_batched  # noqa: E402
from src.utils import get_device  # noqa: E402


def log(message: str = '') -> None:
    print(message, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='L2I 批量 vs 串行推理')
    ap.add_argument('--instances', type=int, default=100)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed', type=int, default=20261218)
    ap.add_argument('--budgets', default='10,25')
    ap.add_argument('--ckpt', default='results/checkpoints/l2i_gnn_l2i.pt')
    args = ap.parse_args(argv)

    import torch

    from scripts.l2i.eval import _load_picker
    from src.l2i.gnn import GNNScorer

    ckpt = torch.load(ROOT / args.ckpt, map_location='cpu', weights_only=False)
    if str(ckpt.get('arch', '')).lower() != 'gnn':
        log('[error] 批量推理只对 GNN 版本有意义（MLP 用 numpy 本来就快）')
        return 2
    model = GNNScorer(hidden=int(ckpt.get('gnn_hidden', 48)), head_hidden=int(ckpt.get('head_hidden', 64)))
    model.load_state_dict(ckpt['state_dict'])
    model.to(get_device('cuda')).eval()
    pick, _ckpt, _backend = _load_picker(ROOT / args.ckpt, get_device('cuda'))
    k = int(ckpt.get('k', 10))
    candidates = int(ckpt.get('candidates', 8))

    instances = build_instances(n=int(args.n), num=int(args.instances), seed=int(args.seed))
    dists = [inst.dist for inst in instances]
    starts = [nearest_neighbor(d) for d in dists]
    budgets = [None] + [int(x) for x in str(args.budgets).split(',') if x.strip()]

    rows = []
    for max_moves in budgets:
        label = 'full' if max_moves is None else f'@{max_moves}'

        # ---- serial ----
        t0 = time.perf_counter()
        tours_serial = []
        for d, s in zip(dists, starts):
            tour, _ = run_scorer(pick, d, s, k=k, candidates=candidates, max_moves=max_moves)
            tours_serial.append(tour)
        ms_serial = (time.perf_counter() - t0) * 1000 / len(dists)

        # ---- batched ----
        t0 = time.perf_counter()
        tours_batched, _used = run_scorer_batched(
            model, dists, starts, k=k, candidates=candidates, max_moves=max_moves
        )
        ms_batched = (time.perf_counter() - t0) * 1000 / len(dists)

        same = all(
            np.array_equal(a, b) for a, b in zip(tours_serial, tours_batched)
        )
        cost_serial = np.mean([float(d[t, np.roll(t, -1)].sum()) for d, t in zip(dists, tours_serial)])
        cost_batched = np.mean([float(d[t, np.roll(t, -1)].sum()) for d, t in zip(dists, tours_batched)])

        rows.append(
            {
                'budget': label,
                'cost_serial': float(cost_serial),
                'cost_batched': float(cost_batched),
                'same_tours': bool(same),
                'ms_serial': float(ms_serial),
                'ms_batched': float(ms_batched),
                'speedup': float(ms_serial / ms_batched),
            }
        )
        log(f'{label:<5} serial {ms_serial:7.2f} ms/inst   batched {ms_batched:7.2f} ms/inst   '
            f'speedup {ms_serial / ms_batched:5.2f}x   same_tours={same}')

    out = ROOT / 'results' / f'batch_l2i_seed{args.seed}.csv'
    with open(out, 'w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    log(f'已写入: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
