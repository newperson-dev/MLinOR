"""配置系统测试：继承、覆盖、类型解析、写回。"""

from pathlib import Path

import pytest

from src.config import Config, deep_merge, load_config, save_config

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / 'configs' / 'smoke.yaml'


def test_inherits_and_attribute_access():
    """smoke.yaml 继承 base.yaml，覆盖的项生效、没覆盖的项from base 里来。"""
    cfg = load_config(SMOKE)

    assert cfg.instance.n == 10          # smoke 覆盖（base 是 50）
    assert cfg.train.batch_size == 4     # smoke 覆盖
    assert cfg.model.embed_dim == 128    # 只来自 base
    assert cfg.distance.name == 'euclidean'
    assert cfg.meta.source.endswith('smoke.yaml')


def test_override_types_are_parsed():
    """覆盖项按 YAML 解析：8 是 int，false 是 bool。"""
    cfg = load_config(
        SMOKE,
        ['train.batch_size=8', 'distance.name=manhattan', 'log.tensorboard=false'],
    )

    assert cfg.train.batch_size == 8
    assert isinstance(cfg.train.batch_size, int)
    assert cfg.distance.name == 'manhattan'
    assert cfg.log.tensorboard is False
    assert cfg.meta.overrides == ['train.batch_size=8', 'distance.name=manhattan', 'log.tensorboard=false']


def test_override_scientific_notation():
    """`1e-5` 这种 YAML 里会被当字符串的写法，要能转成 float。"""
    cfg = load_config(SMOKE, ['train.lr=1e-5'])
    assert cfg.train.lr == pytest.approx(1e-5)
    assert isinstance(cfg.train.lr, float)


def test_override_creates_missing_path():
    """覆盖一个原本不存在的嵌套键，应自动建出来。"""
    cfg = load_config(SMOKE, ['extra.deep.key=42'])
    assert cfg.extra.deep.key == 42


def test_missing_key_raises_attribute_error():
    cfg = load_config(SMOKE)
    with pytest.raises(AttributeError, match='没有'):
        _ = cfg.not_a_real_key


def test_deep_merge():
    merged = deep_merge({'a': {'b': 1, 'c': 2}, 'd': 9}, {'a': {'c': 3}})
    assert merged == {'a': {'b': 1, 'c': 3}, 'd': 9}


def test_save_and_reload_roundtrip(tmp_path):
    cfg = load_config(SMOKE, ['train.batch_size=7'])
    out = save_config(cfg, tmp_path / 'resolved.yaml')
    assert out.is_file()

    reloaded = load_config(out)
    assert reloaded.train.batch_size == 7
    assert reloaded.instance.n == cfg.instance.n


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config(ROOT / 'configs' / 'no_such_file.yaml')


def test_bad_override_expression():
    cfg = Config({'a': 1})
    from src.config import _apply_override

    with pytest.raises(ValueError):
        _apply_override(cfg, 'no_equals_sign')
