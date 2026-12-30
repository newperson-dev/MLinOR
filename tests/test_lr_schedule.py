"""学习率调度器的测试（CPU，纯张量操作，不跑训练）。

为什么单独测：plateau 只在"验证集连续 N 轮不改进"时才降档，正常训练里很难稳定复现，
一旦写错（比如推进频率错、传错指标），表现就是"训练不收敛"而看不出原因。
"""

import pytest
import torch

from src.utils import build_lr_scheduler


def _optimizer(lr: float = 1e-3):
    model = torch.nn.Linear(4, 4)
    return torch.optim.Adam(model.parameters(), lr=lr)


def _lr(optimizer) -> float:
    return float(optimizer.param_groups[0]['lr'])


# --------------------------------------------------------------------- none


def test_none_returns_no_scheduler():
    scheduler, kind = build_lr_scheduler(_optimizer(), {'type': 'none'}, total_steps=100)
    assert scheduler is None
    assert kind == 'none'


def test_missing_config_defaults_to_none():
    scheduler, kind = build_lr_scheduler(_optimizer(), None, total_steps=100)
    assert scheduler is None and kind == 'none'


# --------------------------------------------------------------------- plateau


def test_plateau_steps_down_after_patience():
    """连续无改进 → lr × factor。

    注意 PyTorch 的语义是 ``num_bad_epochs > patience``（严格大于），
    所以 ``patience=2`` 需要连续 **3** 轮无改进才降档 —— 比 ``EarlyStopper`` 的
    ``counter >= patience`` 多给一轮缓冲。这个差异在配置注释里也写明了。
    """
    opt = _optimizer(1e-3)
    scheduler, kind = build_lr_scheduler(
        opt, {'type': 'plateau', 'patience': 2, 'factor': 0.5, 'min_lr': 1e-6}, total_steps=100
    )
    assert kind == 'plateau'

    scheduler.step(10.0)                      # 拿到最好值
    assert _lr(opt) == pytest.approx(1e-3)

    scheduler.step(10.0)                      # bad=1
    assert _lr(opt) == pytest.approx(1e-3)

    scheduler.step(10.0)                      # bad=2，仍不 > 2
    assert _lr(opt) == pytest.approx(1e-3)

    scheduler.step(10.0)                      # bad=3 > 2 → 降一半
    assert _lr(opt) == pytest.approx(5e-4)


def test_plateau_does_not_step_when_improving():
    opt = _optimizer(1e-3)
    scheduler, _ = build_lr_scheduler(
        opt, {'type': 'plateau', 'patience': 1, 'factor': 0.5, 'min_lr': 1e-6}, total_steps=100
    )
    for value in (10.0, 9.0, 8.0, 7.0, 6.0):
        scheduler.step(value)
    assert _lr(opt) == pytest.approx(1e-3), '一直在改进就不该降学习率'


def test_plateau_respects_min_lr():
    opt = _optimizer(1e-3)
    scheduler, _ = build_lr_scheduler(
        opt, {'type': 'plateau', 'patience': 0, 'factor': 0.1, 'min_lr': 1e-4}, total_steps=100
    )
    for _ in range(10):
        scheduler.step(10.0)
    assert _lr(opt) == pytest.approx(1e-4), '不能降到 min_lr 以下'


def test_plateau_recovers_after_improvement():
    """降档后又出现改进时，计数器要重置，不能继续狂降。"""
    opt = _optimizer(1e-3)
    scheduler, _ = build_lr_scheduler(
        opt, {'type': 'plateau', 'patience': 1, 'factor': 0.5, 'min_lr': 1e-9}, total_steps=100
    )
    scheduler.step(10.0)      # best=10
    scheduler.step(10.0)      # bad=1
    assert _lr(opt) == pytest.approx(1e-3)
    scheduler.step(10.0)      # bad=2 > 1 → 降
    assert _lr(opt) == pytest.approx(5e-4)

    scheduler.step(5.0)       # 大改进 → 重置计数器
    scheduler.step(5.0)       # bad=1
    assert _lr(opt) == pytest.approx(5e-4), '刚改进过，不该降'
    scheduler.step(5.0)       # bad=2 > 1 → 再降
    assert _lr(opt) == pytest.approx(2.5e-4)


# --------------------------------------------------------------------- cosine


def test_cosine_warmup_then_decay():
    opt = _optimizer(1e-3)
    scheduler, kind = build_lr_scheduler(
        opt, {'type': 'cosine', 'warmup_ratio': 0.1, 'min_lr_ratio': 0.01}, total_steps=100
    )
    assert kind == 'cosine'

    lrs = []
    for _ in range(100):
        lrs.append(_lr(opt))
        opt.step()          # ReducLROnPlateau 不需要，但 LambdaLR 需要 optimizer.step 才前进
        scheduler.step()

    assert lrs[0] < 1e-3, 'warmup 起点应该低于目标 lr'
    assert any(abs(v - 1e-3) < 1e-7 for v in lrs[:15]), 'warmup 期间应达到目标 lr'
    assert lrs[-1] < lrs[len(lrs) // 2] < lrs[10], 'warmup 之后应单调下降'
    assert lrs[-1] <= 1e-3 * 0.05, f'末段应退火到接近 min_lr_ratio，实际 {lrs[-1]:.3e}'


def test_unknown_type_raises():
    with pytest.raises(ValueError, match='lr_schedule.type'):
        build_lr_scheduler(_optimizer(), {'type': 'step'}, total_steps=100)
