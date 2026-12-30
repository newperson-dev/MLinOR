"""本项目的环境冒烟测试。

目的：一次性确认后面所有实验都要依赖的积木是好的，而不是等到训练第 3 小时才发现。

用法（在普通 PowerShell 窗口里跑，当前 DSH 会话无法启动任何进程）：

    .\\.venv\\Scripts\\python.exe -m pytest tests -q -s
    # 想让 AI 直接读结果，加一份机器可读报告：
    .\\.venv\\Scripts\\python.exe -m pytest tests -q --junitxml=dsh\\smoke_report.xml

七个测试，从底层到上层：

    1. torch 与显卡架构           —— cu128 轮子到底有没有为 sm_120 编译 kernel
    2. 带 -inf mask 的注意力      —— POMO 解码的核心操作，不能出 NaN
    3. bf16 autocast 前向+反向    —— 8 GB 显存要靠它，w_verify_gpu.py 的 --quick 会跳过这项
    4. POMO 规模的显存水位        —— 估算 n=100 训练时的显存占用
    5. CP-SAT 精确解              —— 小规模"真最优"参照
    6. LKH(elkai) 与真最优一致     —— 中大规模"近优参照"的可信度
    7. DataLoader(num_workers=0)  —— Windows 上不会因为多进程炸掉

第 5、6 项都会和暴力枚举对比：三个独立实现给出同一个最优值，才说明评测的"尺子"是准的。
"""

from __future__ import annotations

import itertools
import math
import random

import pytest

# --------------------------------------------------------------------------- 公共小工具


def _random_int_points(n: int, span: int = 100, seed: int = 0) -> list[tuple[int, int]]:
    """生成 n 个整数坐标点。用整数是为了让 CP-SAT / LKH / 暴力枚举三方比较是精确相等。"""
    rng = random.Random(seed)
    return [(rng.randrange(span), rng.randrange(span)) for _ in range(n)]


def _dist_int(pts: list[tuple[int, int]], scale: int = 100) -> list[list[int]]:
    """整数距离矩阵。scale=100 表示保留两位小数后取整，精度足够做交叉验证。"""
    n = len(pts)
    d = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                dx = pts[i][0] - pts[j][0]
                dy = pts[i][1] - pts[j][1]
                d[i][j] = int(round(math.hypot(dx, dy) * scale))
    return d


def _tour_cost(tour, d) -> int:
    """闭合回路的代价。tour 是节点序列，最后一段回到起点。"""
    n = len(tour)
    return sum(d[tour[i]][tour[(i + 1) % n]] for i in range(n))


def _brute_force_opt(d) -> int:
    """暴力枚举 n! 条回路里的最优。只用于 n<=9，固定 0 号点为起点。"""
    n = len(d)
    best = None
    for perm in itertools.permutations(range(1, n)):
        cost = _tour_cost((0,) + perm, d)
        if best is None or cost < best:
            best = cost
    return best


# --------------------------------------------------------------------------- 1. GPU


def test_01_torch_cuda_and_arch():
    """cu128 轮子是否真的为这张卡编译了 kernel。

    torch.cuda.is_available() 只说明能建上下文；真正会踩的坑是
    "no kernel image is available for execution on the device"，
    所以这里直接检查 arch_list 是否覆盖本卡算力。
    """
    import torch

    assert torch.cuda.is_available(), (
        'CUDA 不可用。检查：驱动是否装了、torch 是否是 +cu128 后缀（不是 +cpu）'
    )

    prop = torch.cuda.get_device_properties(0)
    sm = f'sm_{prop.major}{prop.minor}'
    arch_list = torch.cuda.get_arch_list()

    print(f'\n  torch     : {torch.__version__}')
    print(f'  cuda      : {torch.version.cuda}')
    print(f'  cudnn     : {torch.backends.cudnn.version()}')
    print(f'  gpu       : {prop.name}')
    print(f'  capability: {prop.major}.{prop.minor}  ({sm})')
    print(f'  vram      : {prop.total_memory / 1024 ** 3:.1f} GiB')
    print(f'  arch_list : {arch_list}')

    assert sm in arch_list, (
        f'本 torch 未为 {sm} 编译 kernel（arch_list={arch_list}）。'
        f'需要 torch>=2.7 的 cu128 轮子。'
    )


# --------------------------------------------------------------------------- 2. mask


def test_02_masked_softmax_no_nan():
    """带 -inf mask 的注意力不能出 NaN。

    POMO 解码每步要把"已访问"节点置 -inf；距离矩阵里的"不可达边"也要这样处理。
    一旦整行都是 -inf，softmax 会得到 NaN 并污染整个训练。这里只测"部分 mask"，
    全 -inf 行的处理策略由代码层保证（每步至少有一个可选节点）。
    """
    import torch

    dev = 'cuda'
    torch.manual_seed(0)
    b, n, d = 64, 100, 32

    q = torch.randn(b, n, d, device=dev)
    logits = q @ q.transpose(-1, -2) / math.sqrt(d)      # (b, n, n)
    mask = torch.zeros(b, n, n, dtype=torch.bool, device=dev)
    mask[:, :, 50:] = True                                # 假装后 50 个不可达

    masked = logits.masked_fill(mask, float('-inf'))
    probs = masked.softmax(dim=-1)

    assert torch.isfinite(probs).all(), 'masked softmax 出现了 NaN/Inf'
    assert torch.allclose(
        probs[..., :50].sum(-1), torch.ones(b, n, device=dev), atol=1e-5
    ), '可用位置的概率和不为 1'
    assert torch.count_nonzero(probs[..., 50:]) == 0, '被 mask 的位置概率不为 0'

    print(f'\n  masked softmax ok, max prob = {probs.max().item():.4f}')


# --------------------------------------------------------------------------- 3. AMP


def test_03_bf16_autocast_forward_backward():
    """bf16 autocast 的前向与反向。

    w_verify_gpu.py 用 fp16 测了 autocast，但 --quick 模式下整项被跳过；
    而且 8 GB 卡上我们计划用 bf16（数值范围更大、不易溢出）。
    """
    import torch
    import torch.nn as nn

    assert torch.cuda.is_bf16_supported(), '本卡/本 torch 不支持 bf16'

    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128)
    ).cuda()
    x = torch.randn(32, 128, device='cuda', requires_grad=True)

    with torch.autocast('cuda', dtype=torch.bfloat16):
        y = net(x)
        assert y.dtype == torch.bfloat16, f'autocast 未生效，dtype={y.dtype}'

    y.float().square().mean().backward()

    assert torch.isfinite(y.float()).all(), 'bf16 前向出现 NaN/Inf'
    assert x.grad is not None and torch.isfinite(x.grad).all(), 'bf16 反向梯度异常'

    print(f'\n  bf16 autocast ok, y.dtype={y.dtype}, grad_norm={x.grad.norm().item():.3f}')


# --------------------------------------------------------------------------- 4. 显存


def test_04_vram_headroom_pomo_like():
    """按 POMO 训练时的张量形状压一次显存，确认 8 GB 够用。

    这里只模拟最占显存的那两坨：节点嵌入与 n×n 注意力矩阵。
    真实训练还要乘上编码层数带来的中间激活，所以这里留了余量判断。
    """
    import torch

    assert torch.cuda.is_available()

    batch, n = 64, 100        # 64 个实例 × 100 个节点
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    emb = torch.randn(batch, n, 128, device='cuda')                    # 节点嵌入
    att = torch.randn(batch, n, n, device='cuda')                      # 注意力矩阵
    torch.cuda.synchronize()

    allocated = torch.cuda.memory_allocated() / 1024 ** 3
    reserved = torch.cuda.memory_reserved() / 1024 ** 3
    total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3

    print(f'\n  allocated = {allocated:.2f} GiB / reserved = {reserved:.2f} GiB / total = {total:.1f} GiB')
    print(f'  单层注意力矩阵约 {batch * n * n * 4 / 1024 ** 3:.2f} GiB，隐含了"层数一多就得降 batch"')

    assert allocated < total * 0.5, (
        f'仅基础张量就占了 {allocated:.2f} GiB（卡总共 {total:.1f} GiB），'
        f'训练时必然 OOM，需要降 batch 或降 n'
    )

    del emb, att
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- 5. CP-SAT


def _solve_cpsat(d, time_limit: float = 20.0) -> int:
    """用 CP-SAT 的 AddCircuit 精确求对称 TSP 最优值。"""
    from ortools.sat.python import cp_model

    n = len(d)
    model = cp_model.CpModel()

    x = {}
    arcs = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            x[i, j] = model.NewBoolVar(f'x_{i}_{j}')
            arcs.append((i, j, x[i, j]))

    model.AddCircuit(arcs)                                   # 每个点进出各一次、且是单一回路
    model.Minimize(sum(d[i][j] * x[i, j] for (i, j) in x))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)

    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE), (
        f'CP-SAT 求解失败: {solver.StatusName(status)}'
    )

    succ = {i: j for (i, j), var in x.items() if solver.Value(var)}
    tour = [0]
    while len(tour) < n:
        tour.append(succ[tour[-1]])
    assert len(set(tour)) == n, f'解的不是单一回路: {tour}'
    assert succ[tour[-1]] == 0, '回路没有闭合'

    return _tour_cost(tour, d)


def test_05_cpsat_matches_brute_force():
    """CP-SAT 得到的最优值必须等于暴力枚举的结果。"""
    n = 8
    d = _dist_int(_random_int_points(n, seed=1))

    brute = _brute_force_opt(d)
    cpsat = _solve_cpsat(d)

    print(f'\n  n={n}  brute_force = {brute}   cpsat = {cpsat}')

    assert cpsat == brute, f'CP-SAT ({cpsat}) 与暴力枚举 ({brute}) 不一致，参照解不可信'


# --------------------------------------------------------------------------- 6. LKH


def _solve_lkh(d) -> list[int]:
    """调用 elkai(LKH)。不同版本函数名不同，这里做兼容，并把返回的路线归一化。"""
    import elkai

    for fname in ('solve_int_matrix', 'solve_float_matrix'):
        fn = getattr(elkai, fname, None)
        if fn is not None:
            tour = [int(v) for v in fn(d)]
            break
    else:
        raise AssertionError(
            f'elkai 没有可用的求解函数，现有接口: {[a for a in dir(elkai) if not a.startswith("_")]}'
        )

    # 有的版本会返回"首尾闭合"的 n+1 长序列，去掉重复的终点
    if len(tour) == len(d) + 1 and tour[0] == tour[-1]:
        tour = tour[:-1]

    return tour


def test_06_lkh_matches_brute_force():
    """LKH 在小规模上必须给出真最优 —— 它是我们中大规模 gap 的参照解。"""
    n = 8
    d = _dist_int(_random_int_points(n, seed=2))

    brute = _brute_force_opt(d)
    tour = _solve_lkh(d)

    assert sorted(tour) == list(range(n)), f'LKH 返回的路线不是 0..{n - 1} 的排列: {tour}'
    lkh = _tour_cost(tour, d)

    print(f'\n  n={n}  brute_force = {brute}   lkh = {lkh}   tour = {tour}')

    assert lkh == brute, f'LKH ({lkh}) 与真最优 ({brute}) 不一致，参照解不可信'


# --------------------------------------------------------------------------- 7. DataLoader


def test_07_dataloader_num_workers_zero():
    """Windows 上 num_workers 必须为 0（或配合 if __name__ == '__main__'）。

    我们的实例是训练时在线生成的，本来就该放 GPU 上算，用不到多进程 Worker。
    """
    import torch
    from torch.utils.data import DataLoader, Dataset

    class TinyDataset(Dataset):
        def __len__(self):
            return 32

        def __getitem__(self, idx):
            return torch.randn(2), idx

    loader = DataLoader(TinyDataset(), batch_size=8, num_workers=0, shuffle=False)
    coords, idx = next(iter(loader))

    assert coords.shape == (8, 2), f'batch 形状不对: {tuple(coords.shape)}'
    assert torch.equal(idx, torch.arange(8)), f'batch 索引不对: {idx}'

    print(f'\n  DataLoader(num_workers=0) ok, batch = {tuple(coords.shape)}')
