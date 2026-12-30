"""配置加载与管理。

设计目标：**从"跑通"到"真实训练"只换配置文件，代码不动。**

    configs/base.yaml      全局默认（所有实验继承它）
    configs/smoke.yaml     极小规模，几十秒内跑完，用来验证流程是否通
    configs/tsp20.yaml     真实训练（n=20）
    configs/tsp100.yaml    真实训练（n=100）

三种用法：

    from src.config import load_config

    cfg = load_config('configs/smoke.yaml')            # 继承 base.yaml 并覆盖
    cfg = load_config('configs/smoke.yaml',
                      ['train.batch_size=8', 'distance.name=manhattan'])  # 命令行式覆盖
    cfg.instance.n                                     # 属性访问（=10）
    cfg.train.batch_size                               # 嵌套属性访问（=8）

覆盖值用 YAML 语法解析，所以 `=8` 是 int、`=true` 是 bool、`=1.0e-4` 是 float。
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """支持 `cfg.a.b` 属性访问的字典；嵌套 dict 自动转换。"""

    def __init__(self, data: dict | None = None, **kwargs: Any) -> None:
        super().__init__()
        merged = dict(data or {})
        merged.update(kwargs)
        for key, value in merged.items():
            dict.__setitem__(self, key, _wrap(value))

    # -- 属性访问 --
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f'配置里没有 `{name}`（现有键：{sorted(self.keys())}）') from exc

    def __setattr__(self, name: str, value: Any) -> None:
        dict.__setitem__(self, name, _wrap(value))

    # -- 导出 --
    def to_dict(self) -> dict:
        """转成纯 dict，便于写回文件或打印。"""
        return {k: _unwrap(v) for k, v in self.items()}

    def show(self) -> str:
        return yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False)


def _wrap(value: Any) -> Any:
    if isinstance(value, Config):
        return value
    if isinstance(value, dict):
        return Config(value)
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def _unwrap(value: Any) -> Any:
    if isinstance(value, Config):
        return {k: _unwrap(v) for k, v in value.items()}
    if isinstance(value, dict):
        return {k: _unwrap(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unwrap(v) for v in value]
    return value


def deep_merge(base: dict, override: dict) -> dict:
    """递归合并：override 优先，dict 逐层合并，其它类型直接覆盖。"""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """加载 yaml 配置。

    Args:
        path: 配置文件路径。文件里可以用 `inherits: base.yaml` 继承，
              继承路径相对**当前文件所在目录**解析，支持列出多个父配置。
        overrides: 形如 `['train.batch_size=8', 'distance.name=manhattan']` 的覆盖项。

    Returns:
        Config 对象，同时记录了 `cfg.meta.source`（来源文件绝对路径）。
    """
    path = Path(path)
    raw = _load_tree(path)
    cfg = Config(raw)

    for expr in overrides or []:
        _apply_override(cfg, expr)

    cfg['meta'] = Config({'source': str(path.resolve()), 'overrides': list(overrides or [])})
    return cfg


def _load_tree(path: Path) -> dict:
    """读入单个文件并展开 inherits 链。"""
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f'配置文件不存在: {path}')

    with open(path, encoding='utf-8') as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise TypeError(f'配置文件顶层必须是键值对: {path}')

    parent = raw.pop('inherits', None)
    if parent is None:
        return raw

    parents = parent if isinstance(parent, list) else [parent]
    merged: dict = {}
    for name in parents:
        merged = deep_merge(merged, _load_tree(path.parent / name))
    return deep_merge(merged, raw)


def _apply_override(cfg: Config, expr: str) -> None:
    """把 `a.b.c=value` 写进配置。"""
    if '=' not in expr:
        raise ValueError(f'覆盖项必须是 key=value 形式，收到: {expr!r}')

    key_path, _, raw_value = expr.partition('=')
    keys = [k for k in key_path.strip().split('.') if k]

    node: Any = cfg
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], (dict, Config)):
            node[key] = Config({})
        node = node[key]
    node[keys[-1]] = _parse_value(raw_value.strip())


def _parse_value(text: str) -> Any:
    """先按 YAML 解析，失败再退回字符串；顺手把 `1e-4` 这种科学计数法转成 float。"""
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError:
        return text

    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def save_config(cfg: Config, path: str | Path) -> Path:
    """把（已解析的）配置写回文件，用于记录每次实验的实际参数。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        yaml.safe_dump(cfg.to_dict(), fh, allow_unicode=True, sort_keys=False)
    return path
