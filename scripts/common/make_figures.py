"""生成汇报用图（English labels：matplotlib 默认没有中文字体，英文更稳）。

数据来源：
    results/unified_summary_seed20261218.csv   统一补充实验（同一批 100 个全新 n=100 实例）
    results/tsplib_eval.csv                    TSPLIB 公开算例（10 个实例）
    results/history_tsp20.csv / history_tsp100.csv   L2C 训练曲线

用法：
    python -m scripts.common.make_figures
输出：
    results/figures/*.png
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = ROOT / 'results' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
SUMMARY = ROOT / 'results' / 'unified_summary_seed20261218.csv'


def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------- TSPLIB


def _class(method: str) -> str:
    if method == 'nearest_neighbor':
        return 'NN'
    if method == 'greedy_insertion':
        return 'greedy insertion'
    if method == 'two_opt':
        return '2-opt'
    if method.startswith('anytime_2opt@'):
        return 'anytime 2-opt ' + method.split('@')[1]
    if method == 'lkh':
        return 'LKH'
    if method.startswith('pomo_'):
        return 'POMO'
    if method == 'l2i_gnn':
        return 'L2I (GNN)'
    if method == 'l2i_gnn@10moves':
        return 'L2I (GNN) @10 moves'
    return method


def fig_tsp_mean_gap(rows: list[dict]) -> None:
    order = ['NN', 'greedy insertion', '2-opt', 'anytime 2-opt 23ms',
             'anytime 2-opt 44ms', 'anytime 2-opt 100ms', 'LKH', 'POMO',
             'L2I (GNN)', 'L2I (GNN) @10 moves']
    data: dict[str, list[float]] = {name: [] for name in order}
    for row in rows:
        name = _class(row['method'])
        if name in data:
            data[name].append(float(row['gap_pct']))

    labels = [n for n in order if data[n]]
    means = [float(np.mean(data[n])) for n in labels]
    stds = [float(np.std(data[n])) for n in labels]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = ['#bbbbbb', '#bbbbbb', '#4c72b0', '#55a868', '#55a868', '#55a868',
              '#888888', '#dd8452', '#c44e52', '#c44e52']
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=3, color=colors[: len(labels)])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha='right', fontsize=9)
    ax.set_ylabel('Gap to published optimum (%)')
    ax.set_title('TSPLIB public instances (10 instances): mean gap to known optimum')
    ax.grid(axis='y', alpha=0.3)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                f'{m:.2f}', ha='center', va='bottom', fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'fig1_tsp_mean_gap.png', dpi=150)
    plt.close(fig)


def fig_tsp_per_instance(rows: list[dict]) -> None:
    keep = ['2-opt', 'anytime 2-opt 44ms', 'POMO', 'L2I (GNN)']
    instances = sorted({r['instance'] for r in rows})
    table: dict[str, dict[str, float]] = {inst: {} for inst in instances}
    for row in rows:
        name = _class(row['method'])
        if name in keep:
            table[row['instance']][name] = float(row['gap_pct'])

    x = np.arange(len(instances))
    width = 0.2
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for k, name in enumerate(keep):
        vals = [table[i].get(name, np.nan) for i in instances]
        ax.bar(x + (k - 1.5) * width, vals, width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(instances, rotation=20, fontsize=9)
    ax.set_ylabel('Gap to published optimum (%)')
    ax.set_title('Per-instance gap on TSPLIB: classical baselines vs zero-shot neural methods')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / 'fig2_tsp_per_instance.png', dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- 统一补充实验


def fig_time_quality_unified() -> None:
    """统一补充实验：同一批 100 个全新实例上的"推理时间 - 质量"。

    y 轴是相对 LKH 参照的 gap；横轴是对数刻度的单实例推理时间（不含训练成本）。
    只画关键方法，按家族配色 + 形状 + 图例，标注手工调开避免挤在一起。
    """
    rows = {r['method']: r for r in _read_csv(SUMMARY)}

    # (method key, family, label text, label position in data coordinates)
    points = [
        ('nearest_neighbor', 'classic', 'NN', (0.27, 24.8)),
        ('greedy_insertion', 'classic', 'greedy insertion', (3.4, 19.2)),
        ('two_opt', 'classic', '2-opt', (2.05, 5.9)),
        ('anytime_2opt@23ms', 'anytime', 'multi-start 2-opt: 23 / 44 / 100 ms', (12.0, 0.35)),
        ('anytime_2opt@44ms', 'anytime', None, None),
        ('anytime_2opt@100ms', 'anytime', None, None),
        ('lkh', 'lkh', 'LKH', (830, 0.35)),
        ('pomo_100', 'pomo', 'POMO, 100 starts', (27, 9.9)),
        ('pomo_100+2opt', 'pomo', 'POMO + 2-opt', (13.5, 2.9)),
        ('pomo_100_aug8+2opt', 'pomo', 'POMO, 8 copies + 2-opt', (205, 5.0)),
        ('l2i_gnn', 'l2i', 'L2I GNN', (47, 6.0)),
        ('l2i_mlp_soft', 'l2i', 'L2I MLP', (8.6, 6.2)),
    ]
    families = {
        'classic': ('classic methods', '#4c72b0', 'o'),
        'anytime': ('multi-start 2-opt (time-limited)', '#55a868', 's'),
        'pomo': ('POMO (learned construction)', '#dd8452', 'D'),
        'l2i': ('L2I (learned improvement)', '#c44e52', '^'),
        'lkh': ('LKH (reference)', '#444444', 'X'),
    }

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    seen = set()
    for method, family, label, text_pos in points:
        if method not in rows:
            continue
        row = rows[method]
        ms = float(row['ms_per_instance'])
        gap = float(row['gap_vs_lkh_pct'])
        name, color, marker = families[family]
        ax.scatter(ms, gap, s=95, color=color, marker=marker,
                   label=name if family not in seen else None, zorder=3)
        seen.add(family)
        if label:
            ax.annotate(label, xy=(ms, gap), xytext=text_pos, fontsize=9,
                        color='#222222', ha='left', va='center')

    if 'l2i_gnn' in rows:
        ax.annotate('L2I GNN with cross-instance batching: 21.2 ms (same tours)',
                    xy=(21.2, float(rows['l2i_gnn']['gap_vs_lkh_pct'])),
                    xytext=(3.2, 13.6),
                    fontsize=8.5, color='#c44e52',
                    arrowprops=dict(arrowstyle='->', color='#c44e52', lw=1.0))

    ax.set_xscale('log')
    ax.set_xlabel('Inference time per instance (ms, log scale)', fontsize=11)
    ax.set_ylabel('Gap to LKH reference (%)', fontsize=11)
    ax.set_title('Time vs quality on 100 fresh instances (n = 100, seed 20261218)', fontsize=12)
    ax.grid(alpha=0.3)
    ax.set_xlim(0.15, 2000)
    ax.set_ylim(-0.8, 26)
    ax.legend(fontsize=8.5, loc='upper right')
    fig.tight_layout()
    fig.savefig(OUT / 'fig3_time_quality_unified.png', dpi=150)
    plt.close(fig)


def fig_vs2opt(rows: list[dict]) -> None:
    """统一实例上各方法相对 2-opt 的变化（负 = 更好），带显著性标记。"""
    keep = [r for r in rows if r['method'] != 'two_opt' and r['vs_2opt_pct'] != '']
    names = [r['method'] for r in keep]
    values = [float(r['vs_2opt_pct']) for r in keep]

    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(names))
    colors = ['#c44e52' if v > 0 else '#55a868' for v in values]
    ax.bar(x, values, color=colors)
    ax.axhline(0, color='black', lw=0.8)

    for xi, value, row in zip(x, values, keep):
        p = float(row['p_value']) if row['p_value'] else float('nan')
        stars = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
        offset = 0.06 if value >= 0 else -0.30
        ax.text(xi, value + offset, f'{value:+.2f}%\n{stars}', ha='center', fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('Mean cost difference vs 2-opt (%)')
    ax.set_title('Unified test set: all methods vs single 2-opt (negative = better; stars = Wilcoxon p)')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / 'fig4_vs_2opt_unified.png', dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- 训练曲线 / oracle


def fig_training_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name, title in (
        (axes[0], 'history_tsp20.csv', 'n=20 (100 epochs)'),
        (axes[1], 'history_tsp100.csv', 'n=100 (60 epochs)'),
    ):
        path = ROOT / 'results' / name
        if not path.is_file():
            continue
        rows = _read_csv(path)
        epochs = [int(r['epoch']) for r in rows]
        val = [float(r['val_greedy']) for r in rows]
        sampled = [float(r['cost_mean']) for r in rows]
        ax.plot(epochs, val, label='validation greedy cost', lw=1.6)
        ax.plot(epochs, sampled, label='sampled train cost', lw=1.0, alpha=0.7)
        ax.set_xlabel('epoch')
        ax.set_ylabel('tour cost')
        ax.set_title('L2C (POMO) training: ' + title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'fig5_l2c_training.png', dpi=150)
    plt.close(fig)


def fig_oracle() -> None:
    """20 实例、K=8、前瞻深度 2 的 oracle 天花板与 GNN 兑现率。

    基线是 eval_l2i_gnn.csv 的 2-opt（full 8.1684 / @10 8.4815 / @25 8.1753），
    GNN 是 8.1270 / 8.3827 / 8.1295；天花板是 dsh/05 的 oracle 相对 2-opt 增益
    （1.137 / 1.333 / 1.258 %）。兑现率 = GNN 增益 / 天花板 = 45% / 87% / 45%。
    注：早先误用了 oracle 那次实验的 8.1355/8.3579/8.1458 当分母，口径不一致。
    """
    labels = ['full', '@10 moves', '@25 moves']
    baseline = np.array([8.1684, 8.4815, 8.1753])
    gnn = np.array([8.1270, 8.3827, 8.1295])
    ceiling = np.array([1.137, 1.333, 1.258])
    captured = (baseline - gnn) / baseline * 100

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar(x - 0.22, ceiling, 0.4, label='oracle room (best look-ahead move)', color='#888888')
    ax.bar(x + 0.22, captured, 0.4, label='gain of learned GNN', color='#c44e52')
    for i in range(len(labels)):
        ax.text(x[i] - 0.22, ceiling[i] + 0.02, f'{ceiling[i]:.2f}%', ha='center', fontsize=8)
        ax.text(x[i] + 0.22, captured[i] + 0.02,
                f'{captured[i]:.2f}%\n({captured[i] / ceiling[i] * 100:.0f}%)', ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Improvement over 2-opt best-improvement (%)')
    ax.set_title('Same candidate set: how much of the oracle room does the GNN take?')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'fig6_oracle_ceiling.png', dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- 路线可视化


def fig_routes() -> None:
    """kroA100 上的路线对比：2-opt vs L2I GNN vs 官方最优。"""
    import gzip

    import torch

    from src.baselines.classic import nearest_neighbor, two_opt
    from src.data.tsplib import load_tsplib_set

    inst = load_tsplib_set(ROOT / 'data' / 'tsplib', ['kroA100'])[0]
    coords = inst.coords
    dist = inst.dist

    tour_2opt = two_opt(dist)
    start = nearest_neighbor(dist)

    # L2I GNN
    from scripts.l2i.eval import _load_picker
    from src.l2i.search import run_scorer

    device = torch.device('cpu')
    pick, ckpt, _ = _load_picker(ROOT / 'results' / 'checkpoints' / 'l2i_gnn_l2i.pt', device)
    tour_l2i, _moves = run_scorer(
        pick, dist, start, k=int(ckpt.get('k', 10)), candidates=int(ckpt.get('candidates', 8))
    )

    # 官方最优回路
    opt_path = ROOT / 'data' / 'tsplib' / 'kroA100.opt.tour.gz'
    text = gzip.open(opt_path, 'rt', encoding='utf-8').read()
    nums, in_tour = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith('TOUR_SECTION'):
            in_tour = True
            continue
        if in_tour:
            if s in ('-1', 'EOF', ''):
                break
            nums.extend(int(x) for x in s.split())
    tour_opt = np.asarray(nums, dtype=np.int64) - 1

    def cost(tour):
        return float(dist[tour, np.roll(tour, -1)].sum())

    panels = [('2-opt', tour_2opt), ('L2I GNN', tour_l2i), ('Official optimum', tour_opt)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (title, tour) in zip(axes, panels):
        closed = np.append(tour, tour[0])
        ax.plot(coords[closed, 0], coords[closed, 1], lw=1.1, color='#4c72b0')
        ax.scatter(coords[:, 0], coords[:, 1], s=12, color='#c44e52', zorder=3)
        ax.set_title(f'{title}\ncost={cost(tour):.0f} (gap {cost(tour) / inst.optimum * 100 - 100:.2f}%)',
                     fontsize=10)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle('kroA100 (n=100, optimum 21282): route comparison', fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / 'fig7_routes_kroA100.png', dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- 架构示意


def fig_architecture() -> None:
    """一页看懂两种路线：L2C（构造式）与 L2I（改进式）。"""
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.axis('off')

    def box(x, y, w, h, text, color):
        patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.12',
                               linewidth=1.2, edgecolor=color, facecolor=color + '22')
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=9)

    def arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', lw=1.4, color='#333333'))

    # L2C
    ax.text(0.1, 4.25, 'L2C · construct from scratch (POMO)', fontsize=11, weight='bold', color='#b8663a')
    box(0.1, 2.9, 2.0, 0.9, 'instance coords\nn x 2', '#dd8452')
    box(2.7, 2.9, 2.2, 0.9, 'encoder\n6 x self-attention', '#dd8452')
    box(5.4, 2.9, 2.4, 0.9, 'decoder\npointer attention', '#dd8452')
    box(8.3, 2.9, 3.2, 0.9, 'multi-start rollout (n) + shared baseline\n+ D4 augmentation', '#b8a420')
    arrow(2.1, 3.35, 2.7, 3.35)
    arrow(4.9, 3.35, 5.4, 3.35)
    arrow(7.8, 3.35, 8.3, 3.35)

    # L2I
    ax.text(0.1, 1.9, 'L2I · learn to improve (2-opt move selection)', fontsize=11, weight='bold', color='#b03b3b')
    box(0.1, 0.55, 2.0, 0.9, 'current tour\nfrom NN', '#c44e52')
    box(2.7, 0.55, 2.2, 0.9, 'candidate moves\nkNN, top-K improving', '#c44e52')
    box(5.4, 0.55, 2.4, 0.9, 'edge-GNN on kNN graph\nscore each candidate', '#c44e52')
    box(8.3, 0.55, 3.2, 0.9, 'pick highest score\napply 2-opt, repeat', '#c44e52')
    arrow(2.1, 1.0, 2.7, 1.0)
    arrow(4.9, 1.0, 5.4, 1.0)
    arrow(7.8, 1.0, 8.3, 1.0)

    ax.text(0.1, 0.12, 'Labels for L2I: lookahead oracle (simulate each candidate + best-improvement), '
                       'trained with listwise soft labels. Cost always read from distance matrix.',
            fontsize=8.5, color='#333333')
    fig.tight_layout()
    fig.savefig(OUT / 'fig8_architecture.png', dpi=150)
    plt.close(fig)


def fig_network_internals() -> None:
    """两套模型的内部连接（层数/维度/参数量），PPT 里用来正面回答"网络结构是什么"。"""
    fig, ax = plt.subplots(figsize=(15.5, 7.2))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 7.2)
    ax.axis('off')

    def box(x, y, w, h, text, color, fs=8.2):
        patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.10',
                               linewidth=1.1, edgecolor=color, facecolor=color + '18')
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs)

    def down(x, y1, y2):
        ax.annotate('', xy=(x, y2), xytext=(x, y1),
                    arrowprops=dict(arrowstyle='->', lw=1.3, color='#333333'))

    # ---------------- L2C ----------------
    ax.text(0.15, 7.02, 'L2C  ·  POMO: attention encoder + pointer decoder',
            fontsize=12, weight='bold', color='#b8663a')
    x0, w0 = 0.15, 7.1
    cx = x0 + w0 / 2
    box(x0, 6.10, w0, 0.62,
        'Input: coordinates (100 x 2) — cost is read from the distance matrix, not from coords', '#dd8452')
    down(cx, 6.10, 5.82)
    box(x0, 5.12, w0, 0.70, 'Linear 2 → 128  =>  node embeddings h  (100 × 128)', '#dd8452')
    down(cx, 5.12, 4.84)
    box(x0, 3.62, w0, 1.22,
        'Encoder × 6 layers:\n'
        'BatchNorm → 8-head self-attention (d=128) → residual\n'
        'BatchNorm → FFN 128→512→128 → residual\n'
        '(complete graph: every city attends to all 100 cities)', '#dd8452')
    down(cx, 3.62, 3.34)
    box(x0, 2.68, w0, 0.66, 'Graph embedding g = mean(h)  (128-d)', '#dd8452')
    down(cx, 2.68, 2.40)
    box(x0, 1.02, w0, 1.38,
        'Decoder × 99 sequential steps:\n'
        'q = Linear(384 → 128)([g, first city, previous city])\n'
        'scores = clip( q · Wk hᵀ / √16 ) over 100 cities\n'
        'mask visited → softmax → pick next city', '#dd8452')
    down(cx, 1.02, 0.78)
    box(x0, 0.14, w0, 0.64,
        'POMO: 100 start cities share the encoder + one baseline; + 8 symmetry copies', '#b8a420')

    # ---------------- L2I ----------------
    ax.text(8.2, 7.02, 'L2I  ·  GNN move scorer (edge-level message passing)',
            fontsize=12, weight='bold', color='#b03b3b')
    x1, w1 = 8.2, 7.1
    cx1 = x1 + w1 / 2
    box(x1, 6.10, w1, 0.62,
        'Input: current tour + distance matrix (no coordinates needed)', '#c44e52')
    down(cx1, 6.10, 5.82)
    box(x1, 4.82, w1, 1.00,
        'Graph: kNN edges (k=10, both directions) + tour edges\n'
        'node features (5, all ÷ mean tour edge): prev/next edge, kNN mean, kNN min, chord\n'
        'edge features (3): distance, is-tour-edge, |position gap|/n', '#c44e52')
    down(cx1, 4.82, 4.54)
    box(x1, 3.30, w1, 1.22,
        'EdgeGNN × 2 layers:\n'
        'm_uv = MLP([h_u, h_v, e_uv])\n'
        'h ← h + ReLU( MLP([h, mean_u m_uv]) )', '#c44e52')
    down(cx1, 3.30, 3.02)
    box(x1, 2.28, w1, 0.72,
        'Candidate move (i, j): endpoints t_i, t_j, t_{i+1}, t_{j+1}  →  4 × 48', '#c44e52')
    down(cx1, 2.28, 2.00)
    box(x1, 0.90, w1, 1.08,
        'Score head: [endpoints (192) ; 5 candidate features]\n'
        'Linear(197 → 64) → ReLU → Linear(64 → 1)\n'
        'argmax over top-K improving moves', '#c44e52')
    down(cx1, 0.90, 0.64)
    box(x1, 0.14, w1, 0.48,
        'Search: 20–40 moves per instance; batched across instances: 2.3× faster, same tours', '#c44e52')

    fig.text(0.005, 0.005,
             'L2C: 1.27M params (encoder 1.19M, decoder 0.08M)  ·  99 serial steps  ·  ~25 ms/instance (100 starts), ~9 ms (16 starts)',
             fontsize=7.6, color='#333333')
    fig.text(0.56, 0.005,
             'L2I: 27.2k params (GNN 14.4k, head 12.7k)  ·  scale-normalised features → runs on any distance matrix',
             fontsize=7.6, color='#333333')
    fig.savefig(OUT / 'fig9_network_internals.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def fig_attempts_summary() -> None:
    """我们自己做的几次尝试：相对单起点 2-opt 的平均差（%），带显著性。"""
    items = [
        ('anytime 2-opt @100 ms', -2.93, '<1e-16'),
        ('anytime 2-opt @23 ms', -2.38, '<1e-16'),
        ('POMO + aug8 + 2-opt', -0.67, '0.016'),
        ('L2I hard-state mining', -0.15, '0.92'),
        ('L2I random-phase states', -0.11, '0.62'),
        ('L2I k-step + 2-opt (k=5)', 0.01, '0.60'),
        ('L2I base (GNN)', 0.15, '0.39'),
        ('L2I multi-start 4×10', 0.61, '0.009'),
    ]
    labels = [it[0] for it in items]
    vals = [it[1] for it in items]
    ps = [it[2] for it in items]
    colors = ['#55a868' if v < 0 else '#c44e52' for v in vals]

    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors)
    ax.axvline(0, color='black', lw=0.8)
    for yi, v, p in zip(y, vals, ps):
        if p.startswith('<'):
            stars = '***'
        else:
            pv = float(p)
            stars = '***' if pv < 0.001 else ('**' if pv < 0.01 else ('*' if pv < 0.05 else 'ns'))
        xoff = -0.10 if v < 0 else 0.10
        ax.text(v + xoff, yi, f'{v:+.2f}%  {stars} (p={p})', va='center',
                ha='right' if v < 0 else 'left', fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Mean cost difference vs single-start 2-opt (%) — negative is better')
    ax.set_title('What we tried ourselves: uniform TSP, n=100, 100 fresh instances (seed 20261218)')
    ax.grid(axis='x', alpha=0.3)
    ax.set_xlim(-4.3, 1.9)
    fig.text(0.01, 0.01,
             'also: GNN inference batched across instances: 48.7 → 21.2 ms/instance (2.3×), identical tours',
             fontsize=7.8, color='#333333')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / 'fig10_attempts_summary.png', dpi=150)
    plt.close(fig)


def fig_warm_start() -> None:
    """n=20 预训练 → n=100 热启动 vs 从零开始（同配置 12 轮）。"""
    path_w = ROOT / 'results' / 'history_tsp100_warm20.csv'
    path_s = ROOT / 'results' / 'history_tsp100_scratch20.csv'
    if not (path_w.is_file() and path_s.is_file()):
        return

    def load(name):
        rows = _read_csv(ROOT / 'results' / name)
        rows = [r for r in rows if r.get('val_greedy') not in (None, '')]
        return [int(r['epoch']) for r in rows], [float(r['val_greedy']) for r in rows]

    ew, vw = load('history_tsp100_warm20.csv')
    es, vs = load('history_tsp100_scratch20.csv')

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(es, vs, marker='o', label='from scratch (random init)', color='#4c72b0')
    ax.plot(ew, vw, marker='s', label='warm start from n=20 model', color='#dd8452')
    ax.set_xlabel('epoch (identical config: 16 starts, 8 decoder heads, accum 1)')
    ax.set_ylabel('validation greedy cost (n=100)')
    ax.set_title('Warm start from n=20 reaches in 1 epoch what scratch needs 12 epochs for')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'fig11_warm_start.png', dpi=150)
    plt.close(fig)


def main() -> int:
    tsp_rows = _read_csv(ROOT / 'results' / 'tsplib_eval.csv')
    fig_tsp_mean_gap(tsp_rows)
    fig_tsp_per_instance(tsp_rows)

    if SUMMARY.is_file():
        unified_rows = _read_csv(SUMMARY)
        fig_time_quality_unified()
        fig_vs2opt(unified_rows)

    fig_training_curves()
    fig_oracle()
    fig_routes()
    fig_architecture()
    fig_network_internals()
    fig_attempts_summary()
    fig_warm_start()

    for path in sorted(OUT.glob('*.png')):
        print('wrote', path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
