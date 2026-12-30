"""从下载的 ALL_tsp 里挑出需要的 TSPLIB 实例，整理到 ./data/tsplib。

用法（在项目根目录）：

    python -m scripts.common.prepare_tsplib                 # 默认集合（主表 4 个 + 跨规模 6 个）
    python -m scripts.common.prepare_tsplib --all           # 全部 120 个都拷
    python -m scripts.common.prepare_tsplib --list          # 只看会拷哪些，不动文件
    python -m scripts.common.prepare_tsplib --names kroA100,eil51

做的事：
    1. 复制 <name>.tsp.gz（要拷的实例）；
    2. 有 <name>.opt.tour.gz 的一并复制（配套的最优回路，便于可视化/校验）；
    3. 解析 公开最优值表.txt → data/tsplib/optima.json（`{实例名: 最优值}`）；
    4. 打印每个实例 n、最优值、文件是否齐全。
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.tsplib import CROSS_SCALE, KNOWN_OPTIMA, PRIMARY  # noqa: E402

DEFAULT_SET = PRIMARY + CROSS_SCALE


def log(message: str = '') -> None:
    print(message, flush=True)


def parse_optima(text: str) -> dict[str, int]:
    """解析 TSPLIB 的最优值表（每行 `name : value`）。

    形如 ``dsj1000 : 18659688 (EUC_2D)`` 的行会跳过（同一个实例有多个口径，不取）。
    """
    optima: dict[str, int] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if ':' not in line:
            continue
        name_part, _, value_part = line.partition(':')
        name = name_part.strip()
        value_text = value_part.strip()

        if '(' in value_text:          # 带口径括号的歧义行，跳过
            continue

        match = re.match(r'^\d+', value_text)
        if not match or not re.fullmatch(r'[A-Za-z0-9_]+', name):
            continue

        optima[name] = int(match.group(0))
    return optima


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='把 TSPLIB 实例整理到 data/tsplib')
    ap.add_argument('--src', default='ALL_tsp', help='下载好的 ALL_tsp 目录')
    ap.add_argument('--dst', default='data/tsplib', help='输出目录')
    ap.add_argument('--optima', default='公开最优值表.txt', help='最优值表文本')
    ap.add_argument('--names', default='', help='逗号分隔；留空用默认集合')
    ap.add_argument('--all', action='store_true', help='拷贝目录里全部实例')
    ap.add_argument('--list', action='store_true', help='只列出将拷贝的实例，不复制')
    args = ap.parse_args(argv)

    src = (ROOT / args.src).resolve()
    dst = (ROOT / args.dst).resolve()
    if not src.is_dir():
        log(f'[error] 找不到 {src}')
        return 2

    available = sorted(
        p.name[: -len('.tsp.gz')] for p in src.glob('*.tsp.gz')
    )
    if args.names.strip():
        wanted = [s.strip() for s in args.names.split(',') if s.strip()]
    elif args.all:
        wanted = available
    else:
        wanted = DEFAULT_SET

    missing = [w for w in wanted if w not in available]
    if missing:
        log(f'[warn] 源目录里没有这些实例: {missing}')

    # 最优值表
    optima_path = ROOT / args.optima
    optima: dict[str, int] = {}
    if optima_path.is_file():
        optima = parse_optima(optima_path.read_text(encoding='utf-8', errors='replace'))
    # 解析不到的用代码里内置的表补
    for name, value in KNOWN_OPTIMA.items():
        optima.setdefault(name, value)

    if args.list:
        log(f'源: {src}  ->  目标: {dst}')
        for name in wanted:
            has_tour = (src / f'{name}.opt.tour.gz').is_file()
            log(f'  {name:<10} n=?  optimum={optima.get(name, "?")}  '
                f'tsp={"OK" if name in available else "缺"}  '
                f'opt.tour={"有" if has_tour else "无"}')
        return 0

    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for name in wanted:
        if name not in available:
            continue
        shutil.copy2(src / f'{name}.tsp.gz', dst / f'{name}.tsp.gz')
        copied += 1
        tour = src / f'{name}.opt.tour.gz'
        if tour.is_file():
            shutil.copy2(tour, dst / f'{name}.opt.tour.gz')

    (dst / 'optima.json').write_text(
        json.dumps(optima, ensure_ascii=False, indent=2, sort_keys=True),
        encoding='utf-8',
    )

    log(f'已复制 {copied} 个实例 -> {dst}')
    log(f'已写入最优值表 -> {dst / "optima.json"}（{len(optima)} 条）')
    for name in wanted:
        if name in available:
            log(f'  {name:<10} optimum={optima.get(name, "?")}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
