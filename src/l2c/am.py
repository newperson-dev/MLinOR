"""TSP 的注意力编码-解码器（手写，不依赖 PyG）。

参考：

* Kool et al., *Attention, Learn to Solve Routing Problems!*, ICLR 2019（AM）
* Kwon et al., *POMO: Policy Optimization with Multiple Optima*, NeurIPS 2020

结构：

::

    编码器  coords (B,N,2) → 线性投影 → L × [多头自注意力 + FFN]（每层前置 BatchNorm、带残差）
    解码器  每步用 [图嵌入, 首节点嵌入, 当前节点嵌入] 作 query，对全部节点做指针式注意力
            → tanh 截断 → 逐头 log_softmax 后取平均 → 采样/贪心
            mask 同时屏蔽「已访问」与「不可达（dist=inf）」

两条硬约定：

1. **cost 只用外部传入的 dist 计算**，模型内部不出现欧氏距离 —— 这样同一套模型能跑
   非对称路网矩阵（见 `dsh/02-方法与评测.md` 1.5 节）。
2. **编码与解码分离**。POMO 要跑 n 条起点不同的轨迹，但没必要把编码器算 n 遍：
   先对 B 个实例编码一次，再把嵌入复制 n 份去解码。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

NEG_INF = float('-inf')


# --------------------------------------------------------------------------- 基础模块


class MultiHeadAttention(nn.Module):
    """标准多头注意力；``mask=True`` 的位置被置为 -inf。"""

    def __init__(self, embed_dim: int, num_heads: int, bias: bool = True) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f'embed_dim({embed_dim}) 必须能被 num_heads({num_heads}) 整除')

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.wq = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.wk = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.wv = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.wo = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(
        self,
        query_in: torch.Tensor,      # (B, Nq, d)
        key_value_in: torch.Tensor,  # (B, N, d)
        mask: torch.Tensor | None = None,  # (B, Nq, N) bool，True = 屏蔽
        return_scores: bool = False,
    ):
        batch, nq, dim = query_in.shape
        n = key_value_in.size(1)

        q = self.wq(query_in).view(batch, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.wk(key_value_in).view(batch, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.wv(key_value_in).view(batch, n, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale      # (B, H, Nq, N)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1), NEG_INF)

        attn = scores.softmax(dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(batch, nq, dim)
        out = self.wo(out)

        return (out, scores) if return_scores else out

    def set_num_heads(self, num_heads: int) -> 'MultiHeadAttention':
        """重新解释头的切分方式（**不改权重**）。

        权重形状是 (d, d)，与头数无关，所以可以直接把 8 头改看成 1 头：
        单头时点积在完整 128 维上做，多头时是 8 个 16 维子空间的平均。

        用途：对已训练的 checkpoint 做 A/B，判断"多头平均"是不是在拖后腿。
        """
        embed_dim = self.wq.out_features
        if embed_dim % num_heads != 0:
            raise ValueError(f'embed_dim({embed_dim}) 不能被 num_heads({num_heads}) 整除')
        self.num_heads = int(num_heads)
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        return self


class PointerAttention(nn.Module):
    """指针解码器专用：**只算打分，不做 value 聚合**。

    AM / POMO 的指针机制直接把注意力打分的（多头对数概率）平均当作 logits，
    值投影 ``wv`` 和输出投影 ``wo`` 的乘积结果从头到尾没人用。原来复用了
    ``MultiHeadAttention``，于是每步解码都白算一次 ``attn @ v``，参数表里也多出
    2 × d² 的死权重（d=128 时 32,768 个）。

    这里换成只保留 ``wq / wk`` 的版本：
        * 数学上与原来完全一致（打分只依赖 wq/wk）；
        * 少一次 (B,H,1,N) @ (B,H,N,dh) 的矩阵乘和一次线性层，每步都省；
        * 旧 checkpoint 里的 ``wv / wo`` 由 ``load_policy_state`` 丢弃。
    """

    def __init__(self, embed_dim: int, num_heads: int, bias: bool = False) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f'embed_dim({embed_dim}) 必须能被 num_heads({num_heads}) 整除')
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.wq = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.wk = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(self, query_in: torch.Tensor, key_in: torch.Tensor) -> torch.Tensor:
        """``query_in`` (B,1,d)，``key_in`` (B,N,d) → 打分 ``(B,H,N)``。"""
        batch, nq, dim = query_in.shape
        n = key_in.size(1)
        q = self.wq(query_in).view(batch, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.wk(key_in).view(batch, n, self.num_heads, self.head_dim).transpose(1, 2)
        return torch.matmul(q, k.transpose(-1, -2)).squeeze(-2) * self.scale

    def set_num_heads(self, num_heads: int) -> 'PointerAttention':
        """与 ``MultiHeadAttention.set_num_heads`` 同义：只改头的切分，不动权重。"""
        if self.embed_dim % num_heads != 0:
            raise ValueError(f'embed_dim({self.embed_dim}) 不能被 num_heads({num_heads}) 整除')
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        return self


def load_policy_state(policy: 'TSPPolicy', state_dict: dict) -> int:
    """加载 checkpoint，兼容"删掉值投影之前"的旧权重。

    旧 checkpoint 里有 ``decoder.attn.wv.*`` 与 ``decoder.attn.wo.*``，新模型没有这两个
    线性层；直接 ``load_state_dict`` 会报 unexpected keys。这里把它们丢掉，
    其余键必须一一对上（缺键仍然报错）。返回丢弃的键数。
    """
    current = set(policy.state_dict().keys())
    legacy = {
        key for key in state_dict
        if key.startswith('decoder.attn.wv.') or key.startswith('decoder.attn.wo.')
    }
    unexpected = set(state_dict) - current - legacy
    if unexpected:
        raise RuntimeError(f'checkpoint 有未知权重: {sorted(unexpected)[:5]}')
    missing = current - set(state_dict)
    if missing:
        raise RuntimeError(f'checkpoint 缺少权重: {sorted(missing)[:5]}')
    policy.load_state_dict({key: value for key, value in state_dict.items() if key in current})
    return len(legacy)


class EncoderLayer(nn.Module):
    """AM 的编码层：``x = x + attn(norm1(x))``，``x = x + ffn(norm2(x))``。"""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(embed_dim, num_heads)
        self.norm1 = nn.BatchNorm1d(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.ReLU(),
            nn.Linear(ffn_dim, embed_dim),
        )
        self.norm2 = nn.BatchNorm1d(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, N, d)
        # BatchNorm1d 作用在特征维上，所以要转置进出去
        h = self.norm1(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.self_attn(h, h)

        h = self.norm2(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.ffn(h)
        return x


class GraphAttentionEncoder(nn.Module):
    """多层自注意力编码器：输出每个节点的嵌入与整图嵌入（节点嵌入均值）。"""

    def __init__(
        self,
        in_dim: int = 2,
        embed_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 6,
        ffn_dim: int = 512,
    ) -> None:
        super().__init__()
        self.init = nn.Linear(in_dim, embed_dim)
        self.layers = nn.ModuleList(
            [EncoderLayer(embed_dim, num_heads, ffn_dim) for _ in range(num_layers)]
        )

    def forward(self, coords: torch.Tensor):
        x = self.init(coords)
        for layer in self.layers:
            x = layer(x)
        return x, x.mean(dim=1)


class PointerDecoder(nn.Module):
    """指针式解码：query 由 [图嵌入, 首节点嵌入, 当前节点嵌入] 拼成。

    输出顺序与 AM 原文一致，**不能颠倒**：

        1. 注意力打分 ``scores``
        2. ``clip * tanh(scores / clip)``   —— 截断，防止早期训练梯度爆炸
        3. ``masked_fill(-inf)``            —— 硬屏蔽
        4. 调用方做 ``log_softmax``

    第 3 步必须在第 2 步之后：``tanh(-inf) = -1`` 会把 -inf 变成 ``-clip``，
    等于把硬屏蔽退化成"扣 10 分的软惩罚"，被屏蔽的点仍可能被采样到。
    """

    def __init__(self, embed_dim: int, num_heads: int = 8, tanh_clip: float = 10.0) -> None:
        super().__init__()
        self.project = nn.Linear(3 * embed_dim, embed_dim, bias=False)
        # 指针注意力只打分（wq/wk），不需要 value 投影；旧 checkpoint 的 wv/wo 由
        # load_policy_state 丢弃。见 PointerAttention 的说明。
        self.attn = PointerAttention(embed_dim, num_heads, bias=False)
        self.tanh_clip = float(tanh_clip)

    def forward(
        self,
        graph_emb: torch.Tensor,   # (B, d)
        node_emb: torch.Tensor,    # (B, N, d)
        first_emb: torch.Tensor,   # (B, d)
        prev_emb: torch.Tensor,    # (B, d)
        mask: torch.Tensor,        # (B, N) bool，True = 不可选
    ) -> torch.Tensor:             # 返回 (B, H, N) 的已截断、已屏蔽 logits
        query = self.project(torch.cat([graph_emb, first_emb, prev_emb], dim=-1))

        # 这里不做 mask：先拿原始打分做截断，再硬屏蔽（顺序见类文档）
        scores = self.attn(query.unsqueeze(1), node_emb)                  # (B, H, N)

        scores = self.tanh_clip * torch.tanh(scores / self.tanh_clip)
        return scores.masked_fill(mask.unsqueeze(1), NEG_INF)


# --------------------------------------------------------------------------- 策略


def _gather_nodes(node_emb: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``node_emb[b, idx[b]]``，返回 (B, d)。"""
    batch, dim = node_emb.size(0), node_emb.size(2)
    return node_emb.gather(1, idx.view(batch, 1, 1).expand(batch, 1, dim)).squeeze(1)


def tour_costs(dist: torch.Tensor, tours: torch.Tensor) -> torch.Tensor:
    """用距离矩阵算闭合回路代价：(B, N) tour → (B,) cost。"""
    batch, n = tours.shape
    row = torch.arange(batch, device=tours.device).view(batch, 1)
    nxt = torch.roll(tours, shifts=-1, dims=1)
    return dist[row, tours, nxt].sum(dim=1)


def pointer_log_probs(scores: torch.Tensor) -> torch.Tensor:
    """``(B, H, N)`` 的 logits → ``(B, N)`` 的对数概率。

    多头先按 AM 的做法取对数概率的几何平均（等价于平均 log-prob），**再重新归一化**。

    为什么要多这一步：几何平均之后的分布不再归一（``exp`` 之和通常 0.999~1.001），
    采样器照样能跑，但那已经不是概率分布；到了需要报"某条轨迹的概率"或者做重要性采样时
    会直接错。多一次 ``logsumexp`` 就能保证 ``exp`` 之和严格为 1。
    """
    logp = scores.log_softmax(dim=-1).mean(dim=1)
    return logp - logp.logsumexp(dim=-1, keepdim=True)


class TSPPolicy(nn.Module):
    """编码-解码策略。用法见 ``src/models/pomo.py``。"""

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 6,
        ffn_dim: int = 512,
        tanh_clip: float = 10.0,
        in_dim: int = 2,
        decoder_heads: int | None = None,
    ) -> None:
        super().__init__()
        # AM / POMO 原文的指针解码器是**单头**（SingleHeadAttention）。
        # 多头再对 log 概率取几何平均等价于把分布压平，贪心解码会变弱。
        # 这里默认跟随 num_heads（兼容旧 checkpoint），训练配置里显式设 1 更贴近论文。
        heads = num_heads if decoder_heads is None else int(decoder_heads)

        self.encoder = GraphAttentionEncoder(in_dim, embed_dim, num_heads, num_layers, ffn_dim)
        self.decoder = PointerDecoder(embed_dim, heads, tanh_clip)
        self.tanh_clip = float(tanh_clip)

    # -- 编码一次，解码多次 --
    def encode(self, coords: torch.Tensor):
        return self.encoder(coords)

    def decode(
        self,
        node_emb: torch.Tensor,
        graph_emb: torch.Tensor,
        dist: torch.Tensor,
        start: torch.Tensor | None = None,
        greedy: bool = False,
    ) -> dict:
        """逐点构造回路。

        Args:
            node_emb / graph_emb: ``encode`` 的输出（或复制后的版本）。
            dist: 距离矩阵 ``(B, N, N)``，cost 与"不可达"判断都只用它。
            start: 起始节点 ``(B,)``；``None`` 表示全从 0 号点出发。
            greedy: True 用 argmax，False 按概率采样。
        """
        batch, n, _ = node_emb.shape
        device = node_emb.device

        if start is None:
            start = torch.zeros(batch, dtype=torch.long, device=device)
        start = start.to(device=device, dtype=torch.long).view(batch)

        # 一次性判断有没有不可达边。没有的话，解码循环里就不必每步做 GPU→CPU 同步
        # （`bool(cuda_tensor)` 会强制同步，在 n=100 的 99 步循环里代价很可观）
        has_unreachable = bool(torch.isinf(dist).any())

        visited = torch.zeros(batch, n, dtype=torch.bool, device=device)
        visited.scatter_(1, start.view(batch, 1), True)

        tours = torch.empty(batch, n, dtype=torch.long, device=device)
        tours[:, 0] = start

        current = start
        prev_emb = _gather_nodes(node_emb, current)
        first_emb = prev_emb
        logp_sum = torch.zeros(batch, device=device)

        for step in range(1, n):
            if has_unreachable:
                drow = torch.gather(
                    dist, 1, current.view(batch, 1, 1).expand(batch, 1, n)
                ).squeeze(1)
                mask = visited | torch.isinf(drow)
                # 兜底：整行都被屏蔽时只屏蔽已访问，保证至少有一个可选点
                dead = mask.all(dim=1)
                if bool(dead.any()):
                    mask[dead] = visited[dead]
            else:
                # 必须 clone：masked_fill 会保存 mask 供反向用，
                # 而 visited 在下一步会被 scatter_ 原地修改，共用一个张量会触发版本号冲突
                mask = visited.clone()

            # decoder 内部已按「截断 → 硬屏蔽」的顺序处理
            scores = self.decoder(graph_emb, node_emb, first_emb, prev_emb, mask)  # (B,H,N)
            logp = pointer_log_probs(scores)                                        # (B,N)

            if greedy:
                nxt = logp.argmax(dim=-1)
            else:
                nxt = logp.exp().multinomial(1).squeeze(1)

            logp_sum = logp_sum + logp.gather(1, nxt.view(batch, 1)).squeeze(1)
            tours[:, step] = nxt

            visited.scatter_(1, nxt.view(batch, 1), True)
            current = nxt
            prev_emb = _gather_nodes(node_emb, current)

        return {'tours': tours, 'logp': logp_sum, 'costs': tour_costs(dist, tours)}

    def rollout(
        self,
        coords: torch.Tensor,
        dist: torch.Tensor,
        start: torch.Tensor | None = None,
        greedy: bool = False,
    ) -> dict:
        """编码 + 单起点解码的便捷入口。"""
        node_emb, graph_emb = self.encode(coords)
        return self.decode(node_emb, graph_emb, dist, start=start, greedy=greedy)

    def set_decoder_heads(self, num_heads: int) -> 'TSPPolicy':
        """重新解释解码器的头数（不改权重），用于对比"多头平均 vs 单头"。

        AM / POMO 原文的指针解码器都是**单头**。多头再对 log 概率取平均，
        等价于对各头分布取几何平均，会把分布压平、贪心决策变弱。
        已训练的权重可以两种切分都跑一遍，直接看差多少。
        """
        self.decoder.attn.set_num_heads(num_heads)
        return self
