"""模型层测试。

守四件事：
    1. 形状对、解码结果是合法排列；
    2. mask 真的挡住了（已访问 + 不可达），且概率归一；
    3. cost 只由 dist 算出来（换矩阵就换 cost）；
    4. REINFORCE 的符号方向对 —— 便宜的回路概率要上升，写反了训练就是在"学更差的解"。
"""

import numpy as np
import pytest
import torch

from src.l2c.am import TSPPolicy, pointer_log_probs, tour_costs
from src.l2c.pomo import greedy_solve, pomo_rollout, reinforce_loss


def _batch(n: int = 8, b: int = 3, seed: int = 0):
    from src.data.instances import build_batch

    coords, dist = build_batch(n=n, batch=b, seed=seed)
    return torch.as_tensor(coords), torch.as_tensor(dist)


def _policy(**kwargs) -> TSPPolicy:
    config = {'embed_dim': 32, 'num_heads': 4, 'num_layers': 2, 'ffn_dim': 64}
    config.update(kwargs)
    return TSPPolicy(**config)


# --------------------------------------------------------------------- 形状


def test_encoder_shapes():
    policy = _policy()
    coords, _ = _batch()

    node_emb, graph_emb = policy.encode(coords)
    assert node_emb.shape == (3, 8, 32)
    assert graph_emb.shape == (3, 32)
    assert torch.isfinite(node_emb).all()


def test_rollout_returns_valid_permutation():
    policy = _policy().eval()
    coords, dist = _batch()

    out = policy.rollout(coords, dist, greedy=True)
    tours = out['tours']

    assert tours.shape == (3, 8)
    for row in tours.cpu():
        assert torch.equal(torch.sort(row).values, torch.arange(8))


def test_cost_matches_numpy_recomputation():
    """模型内部算的 cost 必须等于用 numpy 从 dist 复算的结果。"""
    policy = _policy().eval()
    coords, dist = _batch()

    out = policy.rollout(coords, dist, greedy=True)

    tours = out['tours'].cpu().numpy()
    dist_np = dist.cpu().numpy()
    expected = [
        dist_np[i][tours[i], np.roll(tours[i], -1)].sum() for i in range(len(tours))
    ]

    assert np.allclose(out['costs'].cpu().numpy(), expected, atol=1e-4)


def test_cost_only_depends_on_dist():
    """同一批坐标、换一个距离矩阵，cost 必须跟着变 —— 证明没有偷偷用坐标算距离。"""
    policy = _policy().eval()
    coords, dist = _batch()
    scaled = dist * 3.0

    base = policy.rollout(coords, dist, greedy=True)['costs']
    tripled = policy.rollout(coords, scaled, greedy=True)['costs']

    assert torch.allclose(tripled, base * 3.0, atol=1e-3)


# --------------------------------------------------------------------- mask


def test_mask_blocks_and_normalizes():
    """手工喂一个 mask，被遮挡的位置概率必须**严格**为 0，其余和为 1。

    这里曾经抓到过一个真 bug：把 tanh 截断放在 mask 之后，
    ``tanh(-inf) = -1`` 会把硬屏蔽退化成 -clip 的软惩罚，遮挡位置的概率变成 1e-5。
    """
    policy = _policy().eval()
    coords, _ = _batch()

    node_emb, graph_emb = policy.encode(coords)
    batch, n = node_emb.size(0), node_emb.size(1)

    mask = torch.zeros(batch, n, dtype=torch.bool)
    mask[:, 4:] = True                                   # 后一半不可选

    # decoder 返回的是「已截断、已硬屏蔽」的 logits
    logits = policy.decoder(graph_emb, node_emb, node_emb[:, 0], node_emb[:, 0], mask)
    probs = pointer_log_probs(logits).exp()

    assert torch.allclose(probs.sum(-1), torch.ones(batch), atol=1e-6), (
        f'概率和不为 1: {probs.sum(-1).tolist()}'
    )
    assert torch.count_nonzero(probs[mask]) == 0, f'遮挡位置仍有概率: {probs[mask].tolist()}'


def test_unreachable_edges_are_masked():
    """dist 里的 inf 必须被挡住：0 号点不能直接走到 1 号点。"""
    policy = _policy(num_layers=1).eval()

    import numpy as np

    from src.data.distance import TSPInstance, EuclideanProvider
    from src.data.instances import build_batch

    coords_np, dist_np = build_batch(n=6, batch=2, seed=1)
    dist_np[:, 0, 1] = np.inf
    dist_np[:, 1, 0] = np.inf

    coords = torch.as_tensor(coords_np)
    dist = torch.as_tensor(dist_np)
    tour = policy.rollout(coords, dist, start=torch.zeros(2, dtype=torch.long), greedy=True)['tours']

    assert not torch.any(tour[:, 1] == 1), '不可达边被走了'


# --------------------------------------------------------------------- POMO


def test_pomo_shapes_and_distinct_starts():
    policy = _policy().eval()
    coords, dist = _batch()

    out = pomo_rollout(policy, coords, dist)
    assert out['tours'].shape == (3, 8, 8)
    assert out['costs'].shape == (3, 8)
    assert out['logp'].shape == (3, 8)

    tours = out['tours'].cpu()
    for b in range(3):
        for m in range(8):
            assert tours[b, m, 0].item() == m, 'POMO 每条轨迹的起点必须互不相同'
            assert torch.equal(torch.sort(tours[b, m]).values, torch.arange(8))


def test_pomo_num_starts_validation():
    policy = _policy().eval()
    coords, dist = _batch()

    out = pomo_rollout(policy, coords, dist, num_starts=3)
    assert out['costs'].shape == (3, 3)

    with pytest.raises(ValueError):
        pomo_rollout(policy, coords, dist, num_starts=9)


def test_greedy_solve_returns_best_start():
    policy = _policy().eval()
    coords, dist = _batch()

    out = greedy_solve(policy, coords, dist)
    assert torch.allclose(out['costs'], out['all_costs'].min(dim=1).values)


# --------------------------------------------------------------------- 损失


def test_reinforce_loss_matches_manual_formula():
    costs = torch.tensor([[1.0, 3.0], [2.0, 2.0]])
    logp = torch.tensor([[-1.0, -2.0], [-0.5, -1.5]])

    got = reinforce_loss(costs, logp)
    base = costs.mean(dim=1, keepdim=True)
    want = -((base - costs) * logp).mean()

    assert got.item() == pytest.approx(want.item())


def test_reinforce_increases_prob_of_better_tour():
    """符号检验：便宜的那条轨迹，概率必须被推上去。

    写反符号的话这个测试会失败，而不是等到训练 3 小时才发现模型在学更长的回路。
    """
    theta = torch.zeros(2, requires_grad=True)
    optimizer = torch.optim.SGD([theta], lr=0.5)

    costs = torch.tensor([[1.0, 3.0]])        # 0 号轨迹更便宜

    for _ in range(80):
        logp = theta.log_softmax(dim=-1)
        loss = reinforce_loss(costs, logp)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    probs = theta.softmax(dim=-1)
    assert probs[0] > 0.9, f'便宜轨迹的概率没有上升: {probs.tolist()}'


def test_gradients_are_finite():
    policy = _policy()
    coords, dist = _batch()

    out = pomo_rollout(policy, coords, dist)
    loss = reinforce_loss(out['costs'], out['logp'])
    loss.backward()

    grads = [p.grad for p in policy.parameters() if p.grad is not None]
    assert grads, '没有任何参数拿到梯度'
    for g in grads:
        assert torch.isfinite(g).all()


def test_tour_costs_batched():
    dist = torch.tensor(
        [
            [[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]],
        ]
    )
    tours = torch.tensor([[0, 1, 2]])
    assert tour_costs(dist, tours).item() == pytest.approx(1 + 3 + 2)
