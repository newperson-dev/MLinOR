"""通用小工具：随机种子、设备选择、计时。"""

from __future__ import annotations

import contextlib
import math
import random
import time

import numpy as np


def set_seed(seed: int) -> None:
    """一次把 random / numpy / torch(CPU+GPU) 的种子设好。

    torch 是可选依赖：没装也不该让整个工具链挂掉。
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = 'cuda'):
    """按名字取 torch.device；cuda 不可用时退回 cpu 并给出提示。

    只在本机有 GPU 时才 import torch，方便在纯 CPU 环境做单元测试。
    """
    import torch

    if name.startswith('cuda') and not torch.cuda.is_available():
        print(f'[warn] 配置要求 {name}，但 CUDA 不可用，退回 cpu')
        return torch.device('cpu')
    return torch.device(name)


def describe_device(device) -> str:
    """一行描述设备，写进实验记录用。"""
    try:
        import torch
    except ImportError:
        return str(device)

    text = str(device)
    if getattr(device, 'type', None) == 'cuda':
        props = torch.cuda.get_device_properties(device)
        text += f' ({props.name}, {props.total_memory / 1024 ** 3:.1f} GiB)'
    return text


@contextlib.contextmanager
def timer(label: str = ''):
    """`with timer('solve'):` 打印耗时。"""
    start = time.perf_counter()
    yield
    cost = time.perf_counter() - start
    print(f'[time] {label}: {cost:.3f}s' if label else f'[time] {cost:.3f}s')


def build_lr_scheduler(optimizer, lr_cfg: dict | None, total_steps: int):
    """按配置造学习率调度器。

    三种策略：

    ``none``
        常数学习率。
    ``plateau``
        **震荡就降档**：验证指标连续 ``patience`` 次没改进，就把 lr 乘 ``factor``。
        调用方在**每轮结束时**用验证指标 ``scheduler.step(value)`` 推进。
    ``cosine``
        前 ``warmup_ratio`` 比例的步线性 warmup，然后余弦退火到 ``lr × min_lr_ratio``。
        调用方在**每次优化器更新后** ``scheduler.step()`` 推进。

    Returns:
        ``(scheduler 或 None, kind)``；``kind`` 用于决定推进频率（``'plateau'`` 按轮、
        ``'cosine'`` 按步）。
    """
    import torch

    cfg = dict(lr_cfg or {})
    kind = str(cfg.get('type', 'none')).lower()

    if kind in ('none', ''):
        return None, 'none'

    if kind == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=float(cfg.get('factor', 0.5)),
            patience=int(cfg.get('patience', 5)),
            min_lr=float(cfg.get('min_lr', 1e-6)),
        )
        return scheduler, 'plateau'

    if kind == 'cosine':
        warmup = max(1, int(total_steps * float(cfg.get('warmup_ratio', 0.05))))
        min_ratio = float(cfg.get('min_lr_ratio', 0.01))

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, total_steps - warmup)
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda), 'cosine'

    raise ValueError(f"lr_schedule.type 只能是 none/plateau/cosine，收到 {kind!r}")


class EarlyStopper:
    """按验证指标早停。

    设计要点：**用相对改进阈值，不要用绝对阈值**。n=20 时 val≈3.9，n=100 时 val≈8.4，
    同一个绝对阈值在两个规模上含义完全不同；"改进 0.2%" 这种相对口径才是跨规模可比的。

    ``relative=True`` 时，"有改进"的判定是::

        mode='min':  best - value > abs(best) * min_delta

    实测参考（RTX 5060 Laptop，见 dsh/04-性能与显存.md）：

    * n=20：第 2 轮就到 3.904，此后 87 轮都在 ±0.2% 内抖动 → patience=20 约在第 22 轮停
    * n=100：第 53 轮仍在缓慢刷新（8.3996），噪声 ±0.7% → min_delta 太小会误停

    用法::

        stopper = EarlyStopper(patience=20, min_delta=0.002)
        is_best, should_stop = stopper.update(val_cost)
    """

    def __init__(
        self,
        patience: int = 20,
        min_delta: float = 0.002,
        mode: str = 'min',
        relative: bool = True,
    ) -> None:
        if mode not in ('min', 'max'):
            raise ValueError(f"mode 必须是 'min' 或 'max'，收到 {mode!r}")
        if patience < 1:
            raise ValueError(f'patience 必须 >= 1，收到 {patience}')

        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.relative = bool(relative)

        self.best: float | None = None
        self.best_epoch: int | None = None
        self.counter = 0        # 连续多少轮没有"有意义的改进"
        self.epoch = 0          # 已经 update 过多少次（从 1 开始）

    def _threshold(self) -> float:
        if self.best is None:
            return 0.0
        return abs(self.best) * self.min_delta if self.relative else self.min_delta

    def update(self, value: float) -> tuple[bool, bool]:
        """返回 ``(是否刷新最好值, 是否该停)``。"""
        value = float(value)
        self.epoch += 1

        if self.best is None:
            improved = True
        else:
            gain = self.best - value if self.mode == 'min' else value - self.best
            improved = gain > self._threshold()

        if improved:
            self.best = value
            self.best_epoch = self.epoch
            self.counter = 0
        else:
            self.counter += 1

        return improved, self.counter >= self.patience

    def state_dict(self) -> dict:
        return {
            'best': self.best,
            'best_epoch': self.best_epoch,
            'counter': self.counter,
            'epoch': self.epoch,
            'patience': self.patience,
            'min_delta': self.min_delta,
        }

    def __repr__(self) -> str:
        return (
            f'EarlyStopper(patience={self.patience}, min_delta={self.min_delta}, '
            f'mode={self.mode}, relative={self.relative}, '
            f'best={self.best}, best_epoch={self.best_epoch})'
        )
