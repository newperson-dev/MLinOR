"""POMO：多起点轨迹 + 共享基线（Kwon et al., NeurIPS 2020）。

和普通 REINFORCE 的差别只有两点，但效果显著：

1. **多起点**：从每个节点各出发一次，得到 n 条轨迹。TSP 的最优回路与起点无关，
   这 n 条轨迹天然是"同一个最优解的 n 种走法"，样本利用率直接乘 n。
2. **共享基线**：用这 n 条轨迹的均值当 baseline，不需要 Critic 网络 ——
   少一半参数、少一套调参，方差反而更低。

实现上有个性能要点：**编码只做一次**。先对 B 个实例编码，再把嵌入按 ``repeat_interleave``
复制 n 份去解码；否则等于把编码器也做了 n 遍。

损失约定：**reward = -cost**（cost 越低越好），因此
``advantage = baseline - cost``，``loss = -mean(advantage * logp)``。
`tests/test_models.py::test_reinforce_increases_prob_of_better_tour` 会验证这个符号。
"""

from __future__ import annotations

import torch

from .am import TSPPolicy


def pomo_rollout(
    policy: TSPPolicy,
    coords: torch.Tensor,
    dist: torch.Tensor,
    num_starts: int | None = None,
    greedy: bool = False,
) -> dict:
    """跑 POMO 的多起点轨迹。

    Args:
        policy: ``TSPPolicy``。
        coords: ``(B, N, 2)``。
        dist: ``(B, N, N)``，cost 与不可达判断都只用它。
        num_starts: 起点个数，默认 = N（每个节点各一个）。必须 <= N。
        greedy: True 时 argmax（评测用），False 时采样（训练用）。

    Returns:
        ``{'tours': (B, M, N), 'logp': (B, M), 'costs': (B, M)}``
    """
    batch, n, _ = coords.shape
    m = n if num_starts is None else int(num_starts)
    if not 1 <= m <= n:
        raise ValueError(f'num_starts 必须在 [1, {n}] 内，收到 {m}')

    node_emb, graph_emb = policy.encode(coords)          # 编码一次：(B, N, d) / (B, d)

    if m > 1:
        node_emb = node_emb.repeat_interleave(m, dim=0)
        graph_emb = graph_emb.repeat_interleave(m, dim=0)
        dist_expanded = dist.repeat_interleave(m, dim=0)
        starts = torch.arange(m, device=coords.device).repeat(batch)
    else:
        dist_expanded = dist
        starts = None

    out = policy.decode(node_emb, graph_emb, dist_expanded, start=starts, greedy=greedy)

    return {
        'tours': out['tours'].view(batch, m, n),
        'logp': out['logp'].view(batch, m),
        'costs': out['costs'].view(batch, m),
    }


def d4_coords(coords: torch.Tensor) -> torch.Tensor:
    """把每批坐标做正方形的 8 个对称变换（D4 群），返回 ``(B*8, N, 2)``。

    POMO 的实例增强就是这个：**距离矩阵完全不变**，只是把同一批点"转一下/翻一下"再喂模型。
    TSP 的最优回路在旋转/翻转下不变，所以模型对变换后的输入会给出不同的解，
    取这 8 个解里最好的那个 ≈ 不训练就多搜了 8 倍。

    注意：
        * 只对**有坐标**的欧氏类实例有效；纯矩阵实例（explicit/road）没有坐标，用不了；
        * 变换是正方形上的等距映射，``dist`` 不需要重算 —— 这是它"免费"的原因。
    """
    if coords.size(-1) != 2:
        raise ValueError(f'D4 变换只支持二维坐标，收到 {tuple(coords.shape)}')

    x = coords[..., 0:1]
    y = coords[..., 1:2]
    one = torch.ones_like(x)

    variants = [
        torch.cat([x, y], dim=-1),                  # 原样
        torch.cat([y, one - x], dim=-1),            # 旋转 90°
        torch.cat([one - x, one - y], dim=-1),      # 旋转 180°
        torch.cat([one - y, x], dim=-1),            # 旋转 270°
        torch.cat([y, x], dim=-1),                  # 主对角翻转
        torch.cat([one - x, y], dim=-1),            # 左右翻转
        torch.cat([x, one - y], dim=-1),            # 上下翻转
        torch.cat([one - y, one - x], dim=-1),      # 副对角翻转
    ]
    stacked = torch.stack(variants, dim=1)          # (B, 8, N, 2)
    return stacked.flatten(0, 1)                    # (B*8, N, 2)


def pomo_rollout_augmented(
    policy: TSPPolicy,
    coords: torch.Tensor,
    dist: torch.Tensor,
    num_starts: int | None = None,
    augment: int = 8,
    greedy: bool = False,
) -> dict:
    """POMO + 实例增强：每个实例跑 ``augment`` 个对称变体，各带 ``num_starts`` 条轨迹。

    Returns:
        ``{'tours': (B, augment*M, N), 'costs': (B, augment*M)}``。
        **cost 一律用原始 dist 计算**（对称变换不改变两两距离）。
    """
    if augment not in (1, 2, 4, 8):
        raise ValueError(f'augment 只支持 1/2/4/8（D4 的子群），收到 {augment}')

    batch, n, _ = coords.shape
    m = n if num_starts is None else int(num_starts)

    if augment > 1:
        all_coords = d4_coords(coords)[: batch * augment]   # 按实例取前 augment 个变体
        dist_expanded = dist.repeat_interleave(augment, dim=0)
    else:
        all_coords = coords
        dist_expanded = dist

    node_emb, graph_emb = policy.encode(all_coords)          # 每个变体编码一次
    node_emb = node_emb.repeat_interleave(m, dim=0)
    graph_emb = graph_emb.repeat_interleave(m, dim=0)
    dist_expanded = dist_expanded.repeat_interleave(m, dim=0)
    starts = torch.arange(m, device=coords.device).repeat(batch * augment)

    out = policy.decode(node_emb, graph_emb, dist_expanded, start=starts, greedy=greedy)

    total = augment * m
    return {
        'tours': out['tours'].view(batch, total, n),
        'logp': out['logp'].view(batch, total),
        'costs': out['costs'].view(batch, total),
    }


def reinforce_loss(
    costs: torch.Tensor,
    logp: torch.Tensor,
    baseline: str | torch.Tensor = 'pomo',
    normalize: bool = False,
) -> torch.Tensor:
    """REINFORCE + 基线的损失（越小越好）。

    Args:
        costs: ``(B, M)`` 各条轨迹的代价。
        logp: ``(B, M)`` 各条轨迹的联合对数概率（应为负数）。
        baseline: ``'pomo'`` 用同一实例内 M 条轨迹的均值；``'none'`` 不用基线；
            也可以直接传一个 ``(B, M)`` 或 ``(B, 1)`` 的张量（例如 greedy rollout 基线）。
        normalize: 是否把 advantage 按实例内标准差归一化（POMO 原文未用，默认关）。
    """
    if baseline == 'pomo':
        base = costs.mean(dim=1, keepdim=True)
    elif baseline == 'none':
        base = torch.zeros_like(costs)
    elif isinstance(baseline, torch.Tensor):
        base = baseline
    else:
        raise ValueError(f'不认识的 baseline: {baseline!r}')

    advantage = base - costs          # reward = -cost
    if normalize:
        advantage = advantage / (costs.std(dim=1, keepdim=True) + 1e-8)

    return -(advantage.detach() * logp).mean()


@torch.no_grad()
def greedy_solve(
    policy: TSPPolicy,
    coords: torch.Tensor,
    dist: torch.Tensor,
    num_starts: int | None = None,
    augment: int = 1,
) -> dict:
    """评测用：多起点贪心，取每条实例里最好的那条轨迹。

    ``augment > 1`` 时启用 D4 对称实例增强（8 个变体 × num_starts 条轨迹取最优）。
    """
    was_training = policy.training
    policy.eval()

    if augment > 1:
        out = pomo_rollout_augmented(
            policy, coords, dist, num_starts=num_starts, augment=augment, greedy=True
        )
    else:
        out = pomo_rollout(policy, coords, dist, num_starts=num_starts, greedy=True)
    costs = out['costs']
    best_cost, best_idx = costs.min(dim=1)

    batch = coords.size(0)
    tours = out['tours'][torch.arange(batch, device=coords.device), best_idx]

    policy.train(was_training)
    return {'tours': tours, 'costs': best_cost, 'all_costs': costs}
