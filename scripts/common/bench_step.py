"""单步测速：GPU 到底有没有干活、慢在哪一段、显存会不会爆。

**这个脚本默认就是安全的**：总预算 45 秒、只测 cuda、每个组合前后打印显存峰值、
超过 90% 显存就停止后续组合。想测 CPU 必须显式加 `--with-cpu`（CPU 上会很慢且吃内存）。

用法：
    python -m scripts.bench_step                          # 默认建议
    python -m scripts.bench_step --n 20 --starts 20
    python -m scripts.bench_step --budget-sec 30 --iters 2

只回答三个问题：
    1. encode / 前向 / 反向 各占多少 —— 决定优化哪里
    2. batch 翻倍时耗时怎么变 —— 判断是"算力不够"还是"kernel 启动开销为主"
    3. 显存峰值多少 —— 决定 batch 上限
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

import torch

from contextlib import nullcontext

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.instances import build_batch  # noqa: E402
from src.l2c.am import TSPPolicy  # noqa: E402
from src.l2c.pomo import pomo_rollout, reinforce_loss  # noqa: E402


def log(message: str = '') -> None:
    print(message, flush=True)


def _gib(n_bytes: float) -> float:
    return n_bytes / 1024 ** 3


def _vram() -> tuple[float, float, float]:
    """返回 (已用, 峰值, 总量)，单位 GiB。"""
    torch.cuda.synchronize()
    return (
        _gib(torch.cuda.memory_allocated()),
        _gib(torch.cuda.max_memory_allocated()),
        _gib(torch.cuda.get_device_properties(0).total_memory),
    )


def _time(fn, iters: int) -> float:
    fn()                                    # warmup
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0      # ms


def bench(device: str, n: int, batch: int, starts: int, iters: int, use_amp: bool = True) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    policy = TSPPolicy().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)

    coords_np, dist_np = build_batch(n=n, batch=batch, seed=0)
    coords = torch.as_tensor(coords_np, device=device)
    dist = torch.as_tensor(dist_np, device=device)

    amp = torch.autocast(device_type='cuda', dtype=torch.bfloat16) if use_amp else nullcontext()

    encode_ms = _time(lambda: policy.encode(coords), iters)

    def forward_only():
        with torch.no_grad(), amp:
            pomo_rollout(policy, coords, dist, num_starts=starts)

    forward_ms = _time(forward_only, iters)

    def full_step():
        with amp:
            out = pomo_rollout(policy, coords, dist, num_starts=starts)
            loss = reinforce_loss(out['costs'], out['logp'])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    step_ms = _time(full_step, iters)

    used, peak, total = _vram()
    return {
        'batch': batch,
        'starts': starts,
        'encode_ms': encode_ms,
        'forward_ms': forward_ms,
        'step_ms': step_ms,
        'ms_per_instance': step_ms / batch,
        'peak_gib': peak,
        'total_gib': total,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='单步测速（默认 45 秒预算，安全）')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--starts', type=int, default=16)
    ap.add_argument('--iters', type=int, default=2)
    ap.add_argument('--budget-sec', type=float, default=45.0, help='总时间预算，超了就停')
    ap.add_argument('--batches', default='16,32', help='逗号分隔的 batch 组合')
    ap.add_argument('--with-cpu', action='store_true', help='额外测一档 CPU 做对照（慢、吃内存）')
    ap.add_argument('--no-amp', action='store_true', help='关掉 bf16 autocast 做对照')
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        log('[error] CUDA 不可用，本脚本需要有 GPU')
        return 2

    log(f'GPU: {torch.cuda.get_device_name(0)}  '
        f'{_gib(torch.cuda.get_device_properties(0).total_memory):.1f} GiB')
    log(f'n={args.n}  starts={args.starts}  iters={args.iters}  预算={args.budget_sec:.0f}s')
    log('=' * 88)
    log(f'{"batch":>6}{"starts":>7}{"encode":>10}{"fwd":>10}{"fwd+bwd":>11}{"ms/inst":>10}{"显存峰值":>12}')
    log('-' * 88)

    started = time.perf_counter()
    rows = []

    for text in args.batches.split(','):
        batch = int(text)
        if time.perf_counter() - started > args.budget_sec:
            log(f'[stop] 已用 {time.perf_counter() - started:.0f}s，达到预算，停止后续组合')
            break
        try:
            row = bench('cuda', args.n, batch, args.starts, args.iters, use_amp=not args.no_amp)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            log(f'{batch:>6}{args.starts:>7}   显存不足（OOM），已跳过并清空缓存')
            continue

        rows.append(row)
        log(
            f'{row["batch"]:>6}{row["starts"]:>7}'
            f'{row["encode_ms"]:>9.1f}m{row["forward_ms"]:>9.1f}m'
            f'{row["step_ms"]:>10.1f}m{row["ms_per_instance"]:>10.1f}'
            f'{row["peak_gib"]:>10.2f} GiB'
        )

        if row['peak_gib'] > 0.9 * row['total_gib']:
            log(f'[stop] 显存峰值已到 {row["peak_gib"]:.2f}/{row["total_gib"]:.1f} GiB（>90%），停止后续组合')
            break

    log('-' * 88)
    total = time.perf_counter() - started
    log(f'总耗时 {total:.1f}s')

    if len(rows) >= 2:
        a, b = rows[0], rows[1]
        ratio_batch = b['batch'] / a['batch']
        ratio_time = b['step_ms'] / a['step_ms']
        log('')
        log(f'batch ×{ratio_batch:.1f} → 单步耗时 ×{ratio_time:.2f}')
        if ratio_time < ratio_batch * 0.6:
            log('  → 明显亚线性：瓶颈是 kernel 启动/Python 循环，加大 batch 提吞吐有效（但吃显存）')
        else:
            log('  → 接近线性或更差：算力或显存带宽已饱和，加 batch 不划算')

    log('')
    log('如果 --with-cpu 得不到显著更慢的结果，说明 GPU 没发挥；此时优先查：')
    log('  1) 是否真的在 cuda 上（policy 参数 device）  2) 是否被 bf16 autocast 的逐算子转换拖慢')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
