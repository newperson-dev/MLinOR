"""早停逻辑的测试（纯 Python，不碰 GPU）。

早停的价值体现在两个实测现象上（见 dsh/04-性能与显存.md）：

    n=20  ：第 2 轮 val=3.904，其后 87 轮都在 ±0.2% 内抖动 —— 应该在第 20 轮出头就停
    n=100 ：第 53 轮仍在缓慢刷新 8.3996，噪声 ±0.7% —— min_delta 太小会误停

所以这里要守三件事：
    1. 连续无改进到 patience 才停，不是一有回退就停；
    2. 相对阈值与规模无关（3.9 和 8.4 上同一 min_delta 语义一致）；
    3. 只有超过阈值的改进才重置计数器（防止噪声被当成进步）。
"""

import pytest

from src.utils import EarlyStopper


# --------------------------------------------------------------------- 基本行为


def test_first_update_is_always_best():
    stopper = EarlyStopper(patience=3, min_delta=0.01)
    is_best, should_stop = stopper.update(10.0)

    assert is_best is True
    assert should_stop is False
    assert stopper.best == 10.0
    assert stopper.best_epoch == 1


def test_stops_after_patience_without_improvement():
    stopper = EarlyStopper(patience=3, min_delta=0.01)

    stopper.update(10.0)                      # e1 best
    assert stopper.update(10.0)[1] is False   # e2
    assert stopper.update(10.0)[1] is False   # e3
    assert stopper.update(10.0)[1] is True    # e4 → 连续 3 轮无改进，停


def test_improvement_resets_counter():
    stopper = EarlyStopper(patience=3, min_delta=0.01)

    stopper.update(10.0)
    stopper.update(10.0)
    stopper.update(10.0)
    assert stopper.counter == 2

    assert stopper.update(9.0)[0] is True     # 大幅改进
    assert stopper.counter == 0


# --------------------------------------------------------------------- 阈值语义


def test_relative_threshold_scales_with_magnitude():
    """同样的相对阈值，在 3.9 和 8.4 上对应的绝对改进量不同 —— 这正是用相对阈值的原因。"""
    small = EarlyStopper(patience=5, min_delta=0.002, relative=True)
    small.update(3.9)
    # 改进 0.005（0.13%）< 0.2% → 不算
    assert small.update(3.895)[0] is False
    # 改进 0.02（0.5%）> 0.2% → 算
    assert small.update(3.875)[0] is True

    big = EarlyStopper(patience=5, min_delta=0.002, relative=True)
    big.update(8.4)
    # 同样 0.005 的改进，在 8.4 上只有 0.06% → 更不该算
    assert big.update(8.395)[0] is False
    # 0.02 的改进在 8.4 上是 0.24% > 0.2% → 算
    assert big.update(8.375)[0] is True


def test_absolute_threshold_when_relative_false():
    stopper = EarlyStopper(patience=5, min_delta=0.01, relative=False)

    stopper.update(3.900)
    assert stopper.update(3.895)[0] is False      # 改进 0.005 < 0.01，best 仍是 3.900
    assert stopper.update(3.885)[0] is True       # 相对 best 改进 0.015 > 0.01


def test_threshold_is_strict():
    """恰好等于阈值的改进不算改进（避免浮点噪声被当成进步）。

    这里刻意用二进制可精确表示的数值：``1.0 - 0.75 == 0.25`` 是精确的，
    而 ``1.00 - 0.99`` 实际等于 0.010000000000000009，会把"严格大于"测成假阴性。
    """
    stopper = EarlyStopper(patience=5, min_delta=0.25, relative=False)
    stopper.update(1.0)
    assert stopper.update(0.75)[0] is False       # 改进恰好 0.25 == 阈值 → 不算


def test_max_mode():
    """mode='max' 用于"越大越好"的指标（准确率之类）。"""
    stopper = EarlyStopper(patience=2, min_delta=0.01, mode='max')

    assert stopper.update(0.5)[0] is True
    assert stopper.update(0.49)[0] is False
    assert stopper.update(0.60)[0] is True


# --------------------------------------------------------------------- 参数校验


def test_invalid_arguments():
    with pytest.raises(ValueError):
        EarlyStopper(mode='sideways')
    with pytest.raises(ValueError):
        EarlyStopper(patience=0)


# --------------------------------------------------------------------- 模拟真实曲线


def test_simulates_tsp20_curve():
    """复现 n=20 的真实曲线：第 2 轮 3.904，之后在 3.887~3.927 之间抖动。

    期望：patience=20、min_delta=0.2% 时，在第 20 轮出头停止，
    而不是白跑 100 轮。
    """
    curve = [
        3.9051, 3.9041, 3.8936, 3.8941, 3.9014, 3.9002, 3.9200, 3.9116,
        3.8957, 3.8990, 3.9203, 3.9036, 3.8979, 3.8952, 3.8974, 3.8980,
        3.8946, 3.9000, 3.9015, 3.9040, 3.9059, 3.9048, 3.8967, 3.9042,
        3.9062, 3.9130, 3.9070, 3.9077, 3.9031, 3.9013, 3.9045, 3.8996,
    ]

    stopper = EarlyStopper(patience=20, min_delta=0.002)
    stopped_at = None
    for epoch, value in enumerate(curve, start=1):
        _, should_stop = stopper.update(value)
        if should_stop:
            stopped_at = epoch
            break

    assert stopped_at is not None, '这条曲线明显已经收敛，应当触发早停'
    assert 20 <= stopped_at <= 30, f'停在第 {stopped_at} 轮，与预期(20~30)不符'
    # 最好的那一轮在早期
    assert stopper.best_epoch is not None and stopper.best_epoch <= 5


def test_does_not_stop_on_still_improving_curve():
    """n=100 那样"持续缓慢下降但噪声大"的曲线，不应该早停。"""
    stopper = EarlyStopper(patience=20, min_delta=0.002)

    value = 9.5
    stopped_at = None
    for epoch in range(1, 61):
        value *= 0.996                     # 每轮稳定改进 0.4% > 阈值
        _, should_stop = stopper.update(value)
        if should_stop:
            stopped_at = epoch
            break

    assert stopped_at is None, f'曲线仍在稳定改进，不该在第 {stopped_at} 轮停'
