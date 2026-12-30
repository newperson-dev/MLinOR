"""L2C（POMO）训练入口。

跑法（先用 2 轮确认能跑，再交给"集中运行"）：

    # 我自己验证用：2 轮，几十秒
    python -m scripts.train_l2c --config configs/tsp20.yaml train.epochs=2 train.steps_per_epoch=15

    # 你要集中跑的真实训练
    python -m scripts.train_l2c --config configs/tsp20.yaml      # 100 轮 × 250 步
    python -m scripts.train_l2c --config configs/tsp100.yaml     # 150 轮 × 250 步

输出节奏（长跑时据此判断还活着、还剩多久）：

    [预处理] 完成   —— 配置、模型、验证集、基线都准备好了，接下来开始计时
    [1/100] 完成    —— 每轮结束打印：本轮耗时、采样 cost、验证集贪心 cost、已用/剩余时间
    [完成]          —— 总耗时、验证集前后对比、checkpoint 路径

关注三个数：

    cost_mean     采样轨迹的平均代价，应该缓慢下降
    val_greedy    固定验证集上的贪心代价 —— **唯一可信的"有没有学到"的证据**
    loss          在 0 附近震荡即可（REINFORCE 的 loss 本身不是"越低越好"的指标）
"""

from __future__ import annotations

import argparse
import csv
import math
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
from src.data.instances import build_batch, to_torch  # noqa: E402
from src.l2c.am import TSPPolicy, load_policy_state  # noqa: E402
from src.l2c.pomo import greedy_solve, pomo_rollout, reinforce_loss  # noqa: E402
from src.utils import EarlyStopper, build_lr_scheduler, describe_device, get_device, set_seed  # noqa: E402


def log(message: str = '') -> None:
    """带 flush 的打印：重定向到文件时也能实时看到进度。"""
    print(message, flush=True)


def _fmt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f'{seconds:.0f}s'
    minutes, sec = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f'{minutes}m{sec:02d}s'
    hours, minutes = divmod(minutes, 60)
    return f'{hours}h{minutes:02d}m'


def _sample_batch(cfg, batch: int, seed: int):
    return build_batch(
        dist_spec=cfg.distance,
        n=int(cfg.train.n),
        batch=int(batch),
        seed=int(seed),
        distribution=cfg.instance.distribution,
        integer=bool(cfg.instance.integer),
        span=int(cfg.instance.span),
        **cfg.instance.gen_params,
    )


def _nn_mean_cost(dist_np: np.ndarray) -> float:
    costs = []
    for i in range(dist_np.shape[0]):
        tour = nearest_neighbor(dist_np[i])
        costs.append(float(dist_np[i][tour, np.roll(tour, -1)].sum()))
    return float(np.mean(costs))


def _assert_permutations(tours: torch.Tensor, n: int) -> None:
    """确认解码出来的确实是一条合法回路（mask 写错会立刻暴露）。"""
    flat = tours.reshape(-1, n).cpu()
    expected = torch.arange(n)
    for row in flat:
        if not torch.equal(torch.sort(row).values, expected):
            raise RuntimeError(f'解码结果不是合法排列: {row.tolist()}')


@torch.no_grad()
def _validate(policy: TSPPolicy, coords, dist, num_starts: int | None = None) -> float:
    policy.eval()
    value = greedy_solve(policy, coords, dist, num_starts=num_starts)['costs'].mean().item()
    policy.train()
    return float(value)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='L2C / POMO 训练')
    ap.add_argument('--config', default='configs/smoke.yaml')
    ap.add_argument('--tag', default='', help='给输出文件加后缀，便于区分实验')
    ap.add_argument('--init', default='', help='用另一个 checkpoint 的权重初始化（跨规模/热启动）')
    args, overrides = ap.parse_known_args(argv)

    cfg = load_config(args.config, overrides)
    set_seed(int(cfg.seed))
    device = get_device(cfg.device)

    n = int(cfg.train.n)
    epochs = int(cfg.train.epochs)
    steps = int(cfg.train.steps_per_epoch)
    batch = int(cfg.train.batch_size)
    log_every = max(1, int(cfg.train.log_every))
    amp = str(cfg.train.amp).lower()

    # POMO 起点数：默认全用（= n），n 大时必须调小（100 起点会慢 6 倍以上）
    raw_starts = cfg.train.get('num_starts')
    num_starts = n if raw_starts in (None, 0) else int(raw_starts)
    if num_starts > n:
        raise ValueError(f'train.num_starts({num_starts}) 不能大于 n({n})')

    val_num = int(cfg.eval.get('val_num') or min(64, int(cfg.eval.batch_size)))
    raw_val_starts = cfg.eval.get('val_num_starts')
    val_starts = None if raw_val_starts in (None, 0) else int(raw_val_starts)

    # 梯度累积：等效 batch = batch × accum_steps（显存不变，REINFORCE 方差下降）
    accum_steps = max(1, int(cfg.train.get('accum_steps') or 1))
    normalize_adv = bool(cfg.train.get('normalize_advantage', False))

    # 学习率策略：none | plateau | cosine
    lr_cfg = cfg.train.get('lr_schedule') or {}
    lr_type = str(lr_cfg.get('type', 'none')).lower()

    # 早停（默认开；做跑满对照时用 train.early_stop.enabled=false 关掉）
    es_cfg = cfg.train.get('early_stop') or {}
    es_enabled = bool(es_cfg.get('enabled', True))
    stopper = (
        EarlyStopper(
            patience=int(es_cfg.get('patience', 20)),
            min_delta=float(es_cfg.get('min_delta', 0.002)),
            mode='min',
            relative=True,
        )
        if es_enabled
        else None
    )

    # ---------------------------------------------------------------- 预处理
    log('=' * 72)
    log('[预处理] 开始')
    log(f'  config      : {cfg.meta.source}')
    if overrides:
        log(f'  overrides   : {overrides}')
    log(f'  device      : {describe_device(device)}')
    log(f'  任务         : n={n}  batch={batch}×累积{accum_steps}={batch * accum_steps}  '
        f'POMO 起点={num_starts}  epochs={epochs}  steps/epoch={steps}  amp={amp}')
    log(f'  损失         : advantage 归一化={"开" if normalize_adv else "关"}  '
        f'学习率策略={lr_type}')

    policy = TSPPolicy(
        embed_dim=int(cfg.model.embed_dim),
        num_heads=int(cfg.model.num_heads),
        num_layers=int(cfg.model.num_layers),
        ffn_dim=int(cfg.model.ffn_dim),
        tanh_clip=float(cfg.model.tanh_clip),
        decoder_heads=cfg.model.get('decoder_heads') or None,
    ).to(device)
    n_params = sum(p.numel() for p in policy.parameters())
    log(f'  模型         : {n_params / 1e6:.2f}M 参数（编码 {cfg.model.num_layers} 层，d={cfg.model.embed_dim}，'
        f'解码头 {policy.decoder.attn.num_heads}）')

    # 热启动：从别的 checkpoint（例如 n=20 训好的 POMO）加载权重。
    # 约等于"规模课程"：先在容易的规模上学出直觉，再到 n=100 上微调。
    if args.init:
        init_path = ROOT / args.init
        if not init_path.is_file():
            log(f'[error] 找不到初始化 checkpoint: {init_path}')
            return 2
        init_ckpt = torch.load(init_path, map_location='cpu', weights_only=False)
        dropped = load_policy_state(policy, init_ckpt['state_dict'])
        log(f'  初始权重     : {args.init}（丢弃已废弃键 {dropped} 个）')

    optimizer = torch.optim.Adam(
        policy.parameters(), lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay)
    )

    # ---- 学习率策略 ----
    # plateau：验证集连续 patience 轮没有改进，就把 lr 乘 factor 降一档（"震荡无长进则降步长"）
    # cosine ：5% 步 warmup，再余弦退火到 lr*min_lr_ratio（按 optimizer step 推进）
    total_opt_steps = max(1, (epochs * steps) // accum_steps)
    scheduler, lr_type = build_lr_scheduler(optimizer, lr_cfg, total_opt_steps)

    def _current_lr() -> float:
        return float(optimizer.param_groups[0]['lr'])

    # 固定验证集：训练前后各评一次，用来判断"到底有没有学到"
    val_coords_np, val_dist_np = _sample_batch(cfg, val_num, seed=int(cfg.seed) + 999)
    val_coords, val_dist = to_torch(val_coords_np, val_dist_np, device)

    t_pre = time.perf_counter()
    nn_ref = _nn_mean_cost(val_dist_np)
    before = _validate(policy, val_coords, val_dist, num_starts=val_starts)
    log(f'  验证集       : {val_num} 实例  起点={val_starts or n}  '
        f'最近邻={nn_ref:.4f}  初始贪心={before:.4f}')
    log(f'  预处理耗时   : {_fmt_time(time.perf_counter() - t_pre)}')
    log(f'  总步数       : {epochs * steps}（每步 {batch} 实例 × {num_starts} 条 POMO 轨迹）')
    if stopper is None:
        log('  早停         : 关闭（会跑满所有轮次）')
    else:
        log(f'  早停         : 开启  patience={stopper.patience}  '
            f'min_delta={stopper.min_delta:.4f}（相对）  监控 val_greedy')
    log('[预处理] 完成')
    log('=' * 72)

    # ---------------------------------------------------------------- 训练
    started = time.perf_counter()
    step_time = 0.0
    val_time = 0.0
    history: list[dict] = []
    best_state: dict | None = None
    best_epoch: int | None = None

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        epoch_costs: list[float] = []
        epoch_losses: list[float] = []

        for step in range(steps):
            global_step = (epoch - 1) * steps + step
            coords_np, dist_np = _sample_batch(cfg, batch, seed=int(cfg.seed) + global_step)
            coords, dist = to_torch(coords_np, dist_np, device)

            t0 = time.perf_counter()
            if amp == 'bf16':
                with torch.autocast(device_type=coords.device.type, dtype=torch.bfloat16):
                    out = pomo_rollout(policy, coords, dist, num_starts=num_starts)
                    loss = reinforce_loss(out['costs'], out['logp'], normalize=normalize_adv)
            else:
                out = pomo_rollout(policy, coords, dist, num_starts=num_starts)
                loss = reinforce_loss(out['costs'], out['logp'], normalize=normalize_adv)

            # 梯度累积：每 accum_steps 步才真正更新一次参数（等效 batch 放大 accum 倍）
            (loss / accum_steps).backward()
            step_time += time.perf_counter() - t0

            is_update = ((step + 1) % accum_steps == 0) or (step == steps - 1)
            if is_update:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), float(cfg.train.grad_clip))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if lr_type == 'cosine' and scheduler is not None:
                    scheduler.step()

            epoch_costs.append(out['costs'].mean().item())
            epoch_losses.append(loss.item())

            if log_every > 1 and step % log_every == 0:
                _assert_permutations(out['tours'], n)
                log(
                    f'    epoch {epoch} step {step:>4}  '
                    f'loss={loss.item():+8.4f}  '
                    f'cost_mean={out["costs"].mean().item():8.4f}  '
                    f'{(time.perf_counter() - started):7.1f}s'
                )

        train_sec = time.perf_counter() - epoch_start

        t1 = time.perf_counter()
        val_cost = _validate(policy, val_coords, val_dist, num_starts=val_starts)
        val_sec = time.perf_counter() - t1
        val_time += val_sec

        elapsed = time.perf_counter() - started
        epoch_total = train_sec + val_sec
        eta = epoch_total * (epochs - epoch)

        # ---- 学习率：plateau 策略按验证集表现降档 ----
        lr_before = _current_lr()
        if lr_type == 'plateau' and scheduler is not None:
            scheduler.step(val_cost)
        lr_after = _current_lr()
        if lr_after < lr_before * 0.999:
            log(f'  [学习率] 验证集连续 {lr_cfg.get("patience", 5)} 轮无改进，'
                f'lr {lr_before:.2e} → {lr_after:.2e}')

        # ---- 早停判定 + 保存最好权重 ----
        is_best = False
        should_stop = False
        if stopper is not None:
            is_best, should_stop = stopper.update(val_cost)
            if is_best:
                # 存到 CPU，既省显存又避免后续更新覆盖
                best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                best_epoch = epoch

        history.append(
            {
                'epoch': epoch,
                'train_sec': train_sec,
                'cost_mean': float(np.mean(epoch_costs)),
                'loss_mean': float(np.mean(epoch_losses)),
                'val_greedy': val_cost,
                'best_val': stopper.best if stopper else val_cost,
                'is_best': int(is_best),
                'lr': lr_after,
            }
        )

        best_note = ''
        if stopper is not None and stopper.best is not None:
            best_note = f'  best={stopper.best:.4f}@e{stopper.best_epoch}'
            if stopper.counter > 0:
                best_note += f'（已 {stopper.counter}/{stopper.patience} 轮无改进）'

        log(
            f'[{epoch}/{epochs}] 完成  '
            f'本轮 {_fmt_time(epoch_total)}（训练 {_fmt_time(train_sec)} + 验证 {_fmt_time(val_sec)}）  '
            f'cost_mean={np.mean(epoch_costs):.4f}  loss={np.mean(epoch_losses):+.4f}  '
            f'val_greedy={val_cost:.4f}{best_note}  lr={lr_after:.2e}  '
            f'已用 {_fmt_time(elapsed)}  剩余约 {_fmt_time(eta)}'
        )

        if should_stop:
            log(f'  [早停] 连续 {stopper.patience} 轮没有超过 '
                f'{stopper.min_delta:.2%} 的改进，在第 {epoch} 轮停止（最好 e{stopper.best_epoch}: {stopper.best:.4f}）')
            break

    # ---------------------------------------------------------------- 收尾
    elapsed = time.perf_counter() - started
    ran_epochs = len(history)
    total_steps = max(1, ran_epochs * steps)
    last_val = history[-1]['val_greedy']

    # 回滚到验证集上最好的那版权重（早停的意义就在这）
    if stopper is not None and best_state is not None:
        policy.load_state_dict(best_state)
        with torch.no_grad():
            restored = _validate(policy, val_coords, val_dist, num_starts=val_starts)
        after = restored
        log(f'  已回滚到第 {best_epoch} 轮的最好权重（复评 {restored:.4f}）')
    else:
        after = last_val

    log('=' * 72)
    log(f'[完成] 跑了 {ran_epochs}/{epochs} 轮、{total_steps} 步，耗时 {_fmt_time(elapsed)}'
        f'（{step_time / total_steps * 1000:.1f} ms/step 训练，验证累计 {_fmt_time(val_time)}）')
    log(f'  验证集贪心 cost : {before:.4f} → {after:.4f}（末轮 {last_val:.4f}）  最近邻={nn_ref:.4f}')
    if ran_epochs < epochs:
        log(f'  早停于第 {ran_epochs} 轮，比跑满 {epochs} 轮省下约 {_fmt_time((epochs - ran_epochs) * elapsed / ran_epochs)}')
    if total_steps < 50:
        log('  结论: 步数太少，仅用于确认流程可跑通，不代表效果')
    else:
        log(f'  结论: {"学到东西了" if after < before else "没有改进"}')

    # 历史曲线，便于直接贴进报告
    csv_path = ROOT / cfg.paths.results / f'history_{Path(args.config).stem}{"_" + args.tag if args.tag else ""}.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, 'w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=['epoch', 'train_sec', 'cost_mean', 'loss_mean', 'val_greedy', 'best_val', 'is_best', 'lr'],
        )
        writer.writeheader()
        writer.writerows(history)
    log(f'  训练曲线: {csv_path}')

    # checkpoint 与实盘配置
    ckpt_dir = ROOT / cfg.paths.results / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.config).stem + (f'_{args.tag}' if args.tag else '')
    ckpt_path = ckpt_dir / f'{stem}_l2c.pt'
    torch.save(
        {
            'state_dict': policy.state_dict(),
            'n': n,
            'model': cfg.model.to_dict(),
            'config': cfg.to_dict(),
            'val_greedy': after,
            'epochs_run': ran_epochs,
            'best_epoch': best_epoch,
            'early_stop': stopper.state_dict() if stopper is not None else None,
        },
        ckpt_path,
    )
    save_config(cfg, ckpt_dir / f'{stem}_l2c.config.yaml')
    log(f'  checkpoint: {ckpt_path}')
    log('=' * 72)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
