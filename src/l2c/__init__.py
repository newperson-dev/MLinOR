"""L2C（构造式端到端）—— 学习"从头走出一条完整路线"。

这一层的所有东西只服务于构造式方法：

* ``am.py``   注意力编码器 + 指针解码器（AM 结构）
* ``pomo.py`` 多起点轨迹 + 共享基线 + D4 实例增强 + REINFORCE 损失

配套文件：

* 训练入口 ``scripts/l2c/train.py``
* 评估入口 ``scripts/l2c/eval.py``
* 配置 ``configs/smoke.yaml`` / ``configs/tsp20.yaml`` / ``configs/tsp100.yaml``

改进式（L2I）在 ``src/l2i/``，两者只在"配置 + 数据 + 基线"这三层共享，不互相 import。
"""

from .am import (
    GraphAttentionEncoder,
    MultiHeadAttention,
    PointerDecoder,
    TSPPolicy,
    pointer_log_probs,
    tour_costs,
)
from .pomo import (
    d4_coords,
    greedy_solve,
    pomo_rollout,
    pomo_rollout_augmented,
    reinforce_loss,
)

__all__ = [
    'MultiHeadAttention',
    'GraphAttentionEncoder',
    'PointerDecoder',
    'TSPPolicy',
    'pointer_log_probs',
    'tour_costs',
    'pomo_rollout',
    'pomo_rollout_augmented',
    'd4_coords',
    'reinforce_loss',
    'greedy_solve',
]
