"""L2I 训练：模仿"短程前瞻专家"。

数据是怎么来的：

1. 随机生成一批实例，用最近邻得到初始回路；
2. 在每个状态上，按即时增益取前 ``candidates`` 个**能改进**的 move；
3. 对每个候选执行它、再走 ``lookahead_depth`` 步 best-improvement，得到最终代价；
4. 最终代价最低的那个候选就是标签（"专家会选的 move"）；
5. 用这个专家 move 继续往前走，采集下一个状态。

网络只拿**廉价特征**（见 model.py），目标是近似这个昂贵的前瞻 —— 训练好以后，
选 move 只要一次前向，比"每个候选都模拟几步"便宜一两个数量级。

用法：

    # 冒烟（n=20、120 个状态、几秒钟）
    python -m scripts.l2i.train --config configs/l2i_smoke.yaml

    # 正式（n=100、3000 个状态，约 5~10 分钟）
    python -m scripts.l2i.train --config configs/l2i.yaml
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.classic import nearest_neighbor  # noqa: E402
from src.config import load_config, save_config  # noqa: E402
from src.data.instances import build_instances  # noqa: E402
from src.l2i.gnn import GNNScorer, merge_graphs, state_payload  # noqa: E402
from src.l2i.losses import padded_soft_ce, soft_targets  # noqa: E402
from src.l2i.moves import apply_two_opt, best_move, enumerate_moves  # noqa: E402
from src.l2i.model import NUM_FEATURES, MoveScorer, candidate_features, lookahead_costs  # noqa: E402
from src.utils import describe_device, get_device, set_seed  # noqa: E402


def log(message: str = '') -> None:
    print(message, flush=True)


def _fmt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    return f'{seconds:.0f}s' if seconds < 60 else f'{int(seconds // 60)}m{int(seconds % 60):02d}s'


def collect_dataset(cfg, arch: str = 'mlp') -> list[dict]:
    """采集 (特征, 标签) 状态。返回每个状态一个 dict。

    两个可选开关（默认都关，行为与旧实验一致）：

    * ``l2i.state_sampling: from_nn | random_phase``
      - ``from_nn``（默认）：从最近邻解出发，沿专家轨迹走 ``steps_per_instance`` 步；
      - ``random_phase``：先用 2-opt best-improvement 随机推进 ``0..max_start_moves`` 步，
        再开始采状态。目的：覆盖轨迹中后段，修掉"训练只见过前 8 步"的分布问题。

    * ``l2i.hard_mining: {enabled, keep_fraction}``
      按 "oracle 相对贪心的收益"（``bonus_rel``）排序，只保留前 ``keep_fraction`` 的状态，
      把训练预算花在"贪心会选错"的状态上。
    """
    n = int(cfg.l2i.n)
    num_states = int(cfg.l2i.num_states)
    candidates = int(cfg.l2i.candidates)
    depth = int(cfg.l2i.lookahead_depth)
    k = int(cfg.l2i.k)
    steps_per_instance = int(cfg.l2i.get('steps_per_instance') or 8)

    state_mode = str(cfg.l2i.get('state_sampling', 'from_nn')).lower()
    if state_mode not in ('from_nn', 'random_phase'):
        raise ValueError(f"l2i.state_sampling 只能是 from_nn / random_phase，收到 {state_mode!r}")
    max_start_moves = int(cfg.l2i.get('max_start_moves', 25))

    # random_phase 下，有些实例从接近局部最优的位置开始，采不满 steps_per_instance 个状态；
    # 多生成一倍实例保证最终能凑够 num_states。from_nn 保持原样（历史数字才可比）。
    oversample = 2 if state_mode == 'random_phase' else 1
    num_instances = max(1, int(np.ceil(num_states / steps_per_instance)) * oversample)

    rng = np.random.default_rng(int(cfg.seed))
    instances = build_instances(
        dist_spec=cfg.distance,
        n=n,
        num=num_instances,
        seed=int(rng.integers(1, 2 ** 31 - 1)),
        distribution=cfg.instance.distribution,
        integer=bool(cfg.instance.integer),
        span=int(cfg.instance.span),
    )

    samples: list[dict] = []
    for inst in instances:
        if len(samples) >= num_states:
            break
        tour = nearest_neighbor(inst.dist)

        if state_mode == 'random_phase':
            # 随机推进一段 2-opt 轨迹，把起点拉到自己评估时会走到的状态区间
            advance = int(rng.integers(0, max_start_moves + 1))
            for _ in range(advance):
                mv, delta = best_move(inst.dist, tour, k=k)
                if mv is None or delta >= 0:
                    break
                tour = apply_two_opt(tour, *mv)

        for _ in range(steps_per_instance):
            if len(samples) >= num_states:
                break

            moves, deltas, _ = enumerate_moves(
                inst.dist, tour, k=k, top=candidates, only_improving=True
            )
            if len(moves) < 2:          # 少于两个候选就没有"选择"可学
                break

            costs = lookahead_costs(inst.dist, tour, moves, depth=depth, k=k)
            label = int(np.argmin(costs))
            immediate_best = int(np.argmin(deltas))

            entry = {
                'label': label,
                'costs': costs,                             # 前瞻代价（软标签用）
                'immediate_best': immediate_best,           # 传统 2-opt 会选的
                # oracle 相对贪心的收益：hard-state mining 的排序依据
                'bonus_rel': float(
                    (costs[immediate_best] - costs[label]) / max(costs[label], 1e-12)
                ),
            }
            if arch == 'gnn':
                # GNN 版本存整张图的表示，特征由网络自己从结构里学
                entry['payload'] = state_payload(inst.dist, tour, moves, k)
            else:
                entry['features'] = candidate_features(inst.dist, tour, moves)
            samples.append(entry)

            # 用专家 move 继续走，保证采到的状态位于"我们会实际经过"的轨迹上
            tour = apply_two_opt(tour, int(moves[label, 0]), int(moves[label, 1]))

    # ---- hard-state mining：保留"贪心会选错"的状态 ----
    hm_cfg = cfg.l2i.get('hard_mining') or {}
    if bool(hm_cfg.get('enabled', False)):
        keep_fraction = float(hm_cfg.get('keep_fraction', 0.5))
        keep_fraction = min(1.0, max(1e-3, keep_fraction))
        bonus = np.asarray([s['bonus_rel'] for s in samples], dtype=np.float64)
        keep_n = max(1, int(round(len(samples) * keep_fraction)))
        idx = np.argsort(-bonus)[:keep_n]
        idx = np.sort(idx)
        before = float(bonus.mean())
        samples = [samples[i] for i in idx]
        after = float(np.mean([s['bonus_rel'] for s in samples]))
        log(f'  [hard mining] 保留 {len(samples)}/{len(bonus)} 个状态 '
            f'(keep_fraction={keep_fraction:.2f})，bonus_rel 均值 {before:.4f} -> {after:.4f}')
    else:
        log(f'  状态采样: mode={state_mode}  max_start_moves={max_start_moves}  '
            f'（hard mining 关闭）')

    return samples


def train_model(samples: list[dict], cfg, device, arch: str = 'mlp'):
    torch.manual_seed(int(cfg.seed))
    if arch == 'gnn':
        model = GNNScorer(
            hidden=int(cfg.l2i.get('gnn_hidden', 48)),
            head_hidden=int(cfg.l2i.hidden),
        ).to(device)
    else:
        model = MoveScorer(hidden=int(cfg.l2i.hidden)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.l2i.lr))

    epochs = int(cfg.l2i.epochs)
    batch_states = int(cfg.l2i.batch_states)
    loss_kind = str(cfg.l2i.get('loss', 'ce')).lower()
    soft_tau = float(cfg.l2i.get('soft_tau', 0.1))
    if loss_kind not in ('ce', 'soft'):
        raise ValueError(f"l2i.loss 只能是 ce / soft，收到 {loss_kind!r}")
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        order = np.random.default_rng(epoch).permutation(len(samples))
        total_loss = 0.0
        total_correct = 0
        total_immediate = 0
        batches = 0

        for start in range(0, len(order), batch_states):
            idxs = order[start : start + batch_states]
            labels = [samples[i]['label'] for i in idxs]

            if arch == 'gnn':
                graphs = [samples[i]['payload']['graph'] for i in idxs]
                cands = [samples[i]['payload']['cand'] for i in idxs]
                merged = merge_graphs(graphs, cands)
                lengths = list(merged['lengths'])
                batch = {
                    key: (val.to(device) if torch.is_tensor(val) else val)
                    for key, val in merged.items()
                }
                scores = model(batch)                # (总候选数,)
            else:
                feats = [samples[i]['features'] for i in idxs]
                lengths = [len(f) for f in feats]
                flat = torch.as_tensor(
                    np.concatenate(feats, axis=0), dtype=torch.float32, device=device
                )
                scores = model(flat)                 # (总候选数,)

            # 每个状态的候选数不同，所以要按状态 pad 成 (B, max_cand) 才能用交叉熵；
            # 被 pad 的位置填 -1e9，argmax 永远不会选到它。
            chunks = torch.split(scores, lengths)
            max_len = max(lengths)
            # pad 值用 -1e4 而不是 -inf：软标签里 0 * -inf 会变成 nan
            logits = torch.full((len(chunks), max_len), -1e4, device=device)
            for row, chunk in enumerate(chunks):
                logits[row, : chunk.numel()] = chunk

            if loss_kind == 'soft':
                # listwise 软标签：目标分布由"前瞻最终代价"给出，
                # 这样"第二名只差一点点"和"离谱地差"会被区分开。
                target_soft = np.zeros((len(idxs), max_len), dtype=np.float32)
                for row, idx in enumerate(idxs):
                    p = soft_targets(samples[idx]['costs'], tau=soft_tau)
                    target_soft[row, : len(p)] = p
                loss = padded_soft_ce(logits, torch.as_tensor(target_soft, device=device))
            else:
                target = torch.as_tensor(np.asarray(labels), dtype=torch.long, device=device)
                loss = torch.nn.functional.cross_entropy(logits, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            batches += 1

            picks = logits.argmax(dim=1).tolist()
            for k_idx, pick in enumerate(picks):
                total_correct += int(pick == labels[k_idx])
                total_immediate += int(pick == samples[idxs[k_idx]]['immediate_best'])

        record = {
            'epoch': epoch,
            'loss': total_loss / max(batches, 1),
            'acc_expert': total_correct / len(order),
            'acc_matches_greedy': total_immediate / len(order),
        }
        history.append(record)
        log(
            f'[epoch {epoch}/{epochs}] loss={record["loss"]:.4f}  '
            f'命中前瞻专家={record["acc_expert"]:.1%}  '
            f'与贪心选择相同={record["acc_matches_greedy"]:.1%}'
        )

    return model, history


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='L2I 训练（模仿前瞻专家）')
    ap.add_argument('--config', default='configs/l2i_smoke.yaml')
    ap.add_argument('--tag', default='')
    args, overrides = ap.parse_known_args(argv)

    cfg = load_config(args.config, overrides)
    set_seed(int(cfg.seed))
    device = get_device(cfg.device)

    log('=' * 76)
    log('[预处理] 开始')
    log(f'  config   : {cfg.meta.source}')
    log(f'  device   : {describe_device(device)}')
    log(f'  任务      : n={cfg.l2i.n}  states={cfg.l2i.num_states}  '
        f'candidates={cfg.l2i.candidates}  depth={cfg.l2i.lookahead_depth}  '
        f'epochs={cfg.l2i.epochs}')
    arch = str(cfg.l2i.get('arch', 'mlp')).lower()
    if arch not in ('mlp', 'gnn'):
        raise ValueError(f"l2i.arch 只能是 mlp / gnn，收到 {arch!r}")
    if arch == 'gnn':
        log(f'  模型      : GNNScorer(边级消息传递 2 层, hidden={cfg.l2i.get("gnn_hidden", 48)})')
    else:
        log(f'  模型      : MoveScorer(hidden={cfg.l2i.hidden}, 特征={NUM_FEATURES} 维)')
    log(f'  损失      : {cfg.l2i.get("loss", "ce")}'
        + (f'' if str(cfg.l2i.get('loss', 'ce')).lower() != 'soft'
           else f'  tau={cfg.l2i.get("soft_tau", 0.1)}'))

    t0 = time.perf_counter()
    samples = collect_dataset(cfg, arch)
    if not samples:
        log('[error] 没采到任何状态：检查 candidates / 实例规模')
        return 2
    log(f'  采样完成  : {len(samples)} 个状态，耗时 {_fmt_time(time.perf_counter() - t0)}')
    log('[预处理] 完成')
    log('=' * 76)

    model, history = train_model(samples, cfg, device, arch)

    out_dir = ROOT / 'results' / 'checkpoints'
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.config).stem + (f'_{args.tag}' if args.tag else '')
    ckpt = out_dir / f'{stem}_l2i.pt'
    torch.save(
        {
            'state_dict': model.state_dict(),
            'arch': arch,
            'hidden': int(cfg.l2i.hidden),
            'gnn_hidden': int(cfg.l2i.get('gnn_hidden', 48)),
            'head_hidden': int(cfg.l2i.hidden),
            'num_features': NUM_FEATURES,
            'n': int(cfg.l2i.n),
            'k': int(cfg.l2i.k),
            'candidates': int(cfg.l2i.candidates),
            'config': cfg.to_dict(),
        },
        ckpt,
    )
    save_config(cfg, out_dir / f'{stem}_l2i.config.yaml')

    csv_path = ROOT / 'results' / f'history_{stem}.csv'
    with open(csv_path, 'w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    log('-' * 76)
    log(f'最终：命中前瞻专家 {history[-1]["acc_expert"]:.1%}   '
        f'与贪心选择相同 {history[-1]["acc_matches_greedy"]:.1%}')
    log(f'checkpoint: {ckpt}')
    log(f'训练曲线  : {csv_path}')
    log('=' * 76)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
