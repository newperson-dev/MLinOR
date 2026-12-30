"""打印解析后的配置，确认继承与覆盖符合预期。

用法：
    python -m scripts.show_config configs/smoke.yaml
    python -m scripts.show_config configs/tsp20.yaml train.batch_size=8
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1

    path, overrides = argv[0], argv[1:]
    cfg = load_config(path, overrides)

    print(f'# 来源: {cfg.meta.source}')
    if overrides:
        print(f'# 覆盖: {overrides}')
    print()
    print(cfg.show())
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
