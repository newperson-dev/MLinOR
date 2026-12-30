"""距离矩阵提供者与 TSPInstance 的测试。

重点验证三件事：
    1. 各 provider 的数值口径正确（尤其 TSPLIB 的 nint 规则，写错会让所有 gap 失真）；
    2. 非对称矩阵能被正确识别（决定 POMO 的对称增强能否开）；
    3. TSPInstance 是唯一的 cost 真源，非法 tour 必须报错而不是静默算错。
"""

import numpy as np
import pytest

from src.data.distance import (
    EuclideanProvider,
    ExplicitMatrixProvider,
    ManhattanProvider,
    PNormProvider,
    RoadMatrixProvider,
    TSPInstance,
    TSPLIBEUC2DProvider,
    available_providers,
    make_provider,
)


# --------------------------------------------------------------------- 欧氏


def test_euclidean_known_distances():
    """3-4-5 直角三角形的边长必须一模一样。"""
    pts = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
    d = EuclideanProvider().build(pts)

    assert d.shape == (3, 3)
    assert d.dtype == np.float32
    assert d[0, 1] == pytest.approx(3.0)
    assert d[0, 2] == pytest.approx(4.0)
    assert d[1, 2] == pytest.approx(5.0)


def test_euclidean_symmetric_zero_diagonal():
    pts = np.random.default_rng(0).random((12, 2))
    d = EuclideanProvider().build(pts)

    assert np.allclose(d, d.T), '欧氏距离矩阵必须对称'
    assert np.allclose(np.diag(d), 0.0), '对角线必须为 0'


# --------------------------------------------------------------------- TSPLIB


def test_tsplib_euc_2d_rounding_rule():
    """TSPLIB EUC_2D：**就地四舍五入到最近整数**（nint），不是 ceil。

    | 点对              | r   | nint(r) |
    | 0-1: (0,0)-(0.4,0)   | 0.4 | 0 |
    | 0-2: (0,0)-(1.5,0)   | 1.5 | 2（.5 进位） |
    | 1-2: (0.4,0)-(1.5,0) | 1.1 | 1 |

    注意 0.4 会变成 0：nint 之后两个不同点的距离**可以**为 0，TSPLIB 就是这么定义的。
    曾经写成"nint 后不足则进一"（那是 CEIL_2D），导致 eil51 的最优回路算成 461 而不是 426。
    """
    pts = np.array([[0.0, 0.0], [0.4, 0.0], [1.5, 0.0]])
    d = TSPLIBEUC2DProvider().build(pts)

    expected = np.array([[0, 0, 2], [0, 0, 1], [2, 1, 0]], dtype=np.float32)
    assert np.array_equal(d, expected), f'实际 {d.tolist()}'


def test_tsplib_euc_2d_authentic_optimum():
    """拿官方最优回路反算：eil51 必须正好是 426（这是口径是否正确的硬检验）。"""
    from src.data.tsplib import find_tsplib, read_tsp

    found = find_tsplib('data/tsplib')
    tour_file = None
    if 'eil51' in found:
        base = found['eil51'].parent
        for cand in (base / 'eil51.opt.tour.gz', base / 'eil51.opt.tour'):
            if cand.is_file():
                tour_file = cand
                break
    if 'eil51' not in found or tour_file is None:
        pytest.skip('本地没有 eil51 的 .tsp/.opt.tour，跳过（离线环境）')

    import gzip

    inst = read_tsp(found['eil51'])
    opener = gzip.open if tour_file.suffix == '.gz' else open
    with opener(tour_file, 'rt', encoding='utf-8', errors='replace') as fh:
        text = fh.read()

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

    tour = np.asarray(nums, dtype=np.int64) - 1
    cost = float(inst.dist[tour, np.roll(tour, -1)].sum())
    assert cost == pytest.approx(426.0), f'eil51 最优回路算成了 {cost}，距离口径有误'


def test_tsplib_euc_2d_all_ints():
    """整数坐标 + TSPLIB 口径 ⇒ 距离矩阵全是整数，便于和公开最优值精确比较。"""
    pts = np.random.default_rng(1).integers(0, 100, size=(15, 2)).astype(np.float64)
    d = TSPLIBEUC2DProvider().build(pts)

    assert np.allclose(d, np.rint(d))
    assert d[d > 0].min() >= 1


# --------------------------------------------------------------------- 其它范数


def test_manhattan_known_distance():
    pts = np.array([[0.0, 0.0], [3.0, 4.0]])
    d = ManhattanProvider().build(pts)
    assert d[0, 1] == pytest.approx(7.0)


def test_pnorm_p2_equals_euclidean_and_p1_equals_manhattan():
    pts = np.random.default_rng(2).random((10, 2))

    d_euc = EuclideanProvider().build(pts)
    d_p2 = PNormProvider(p=2.0).build(pts)
    d_p1 = PNormProvider(p=1.0).build(pts)
    d_man = ManhattanProvider().build(pts)

    assert np.allclose(d_p2, d_euc, atol=1e-5)
    assert np.allclose(d_p1, d_man, atol=1e-5)


def test_pnorm_rejects_non_positive_p():
    with pytest.raises(ValueError):
        PNormProvider(p=0)


# --------------------------------------------------------------------- 显式矩阵


def test_explicit_detects_asymmetry():
    """非对称矩阵必须被识别出来 —— 它决定 POMO 的 8 重对称增强开不开。"""
    mat = np.array([[0.0, 1.0, 5.0], [2.0, 0.0, 3.0], [4.0, 6.0, 0.0]])
    provider = ExplicitMatrixProvider(mat)

    assert provider.symmetric is False

    d = provider.build()
    assert d[0, 1] == pytest.approx(1.0)
    assert d[1, 0] == pytest.approx(2.0)
    assert np.allclose(np.diag(d), 0.0)


def test_explicit_symmetric_matrix_detected():
    mat = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert ExplicitMatrixProvider(mat).symmetric is True


def test_explicit_rejects_bad_shape():
    with pytest.raises(ValueError):
        ExplicitMatrixProvider(np.zeros((3, 4)))


def test_road_provider_from_csv(tmp_path):
    """路网 OD 表：从 csv 读 + 统一缩放，非对称要能识别。"""
    mat = np.array([[0.0, 1.5, 9.0], [2.5, 0.0, 1.0], [1.0, 1.0, 0.0]])
    path = tmp_path / 'od.csv'
    np.savetxt(path, mat, delimiter=',')

    provider = RoadMatrixProvider(path, scale=2.0)
    d = provider.build()

    assert d[0, 1] == pytest.approx(3.0)
    assert d[1, 0] == pytest.approx(5.0)
    assert provider.symmetric is False


# --------------------------------------------------------------------- 工厂


def test_make_provider_forms():
    assert isinstance(make_provider('euclidean'), EuclideanProvider)
    assert isinstance(make_provider(None), EuclideanProvider)          # 缺省即欧氏

    p = make_provider({'name': 'pnorm', 'params': {'p': 3}})
    assert isinstance(p, PNormProvider) and p.p == 3.0

    # kwargs 覆盖 yaml 里的 params
    p2 = make_provider({'name': 'pnorm', 'params': {'p': 3}}, p=4)
    assert p2.p == 4.0


def test_make_provider_unknown_name():
    with pytest.raises(KeyError, match='未知的距离类型'):
        make_provider('not_a_provider')


def test_available_providers():
    names = available_providers()
    for expected in ('euclidean', 'tsplib_euc_2d', 'manhattan', 'pnorm', 'explicit', 'road'):
        assert expected in names


# --------------------------------------------------------------------- 实例


def _square_instance() -> TSPInstance:
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    return TSPInstance(dist=EuclideanProvider().build(pts), coords=pts, name='square')


def test_instance_tour_cost():
    inst = _square_instance()
    assert inst.n == 4
    assert inst.tour_cost([0, 1, 2, 3]) == pytest.approx(4.0)
    assert inst.tour_cost([0, 2, 1, 3]) == pytest.approx(2 + 2 * np.sqrt(2))
    # 旋转不变
    assert inst.tour_cost([1, 2, 3, 0]) == pytest.approx(4.0)


def test_instance_rejects_bad_tour():
    inst = _square_instance()
    with pytest.raises(ValueError):
        inst.tour_cost([0, 1, 2])          # 长度不够
    with pytest.raises(ValueError):
        inst.tour_cost([0, 1, 1, 2])       # 有重复
    with pytest.raises(ValueError):
        inst.tour_cost([0, 1, 2, 4])       # 越界


def test_instance_rejects_bad_matrix():
    with pytest.raises(ValueError):
        TSPInstance(dist=np.full((3, 3), -1.0))              # 负距离
    with pytest.raises(ValueError):
        TSPInstance(dist=np.array([[0.0, np.nan], [1.0, 0.0]]))  # NaN
    with pytest.raises(ValueError):
        TSPInstance(dist=np.zeros((3, 4)))                  # 非方阵


def test_instance_accepts_inf_for_unreachable():
    """不可达边用 inf 表示是合法的；解码时要另行 mask。"""
    mat = np.array([[0.0, 1.0], [np.inf, 0.0]])
    inst = TSPInstance(dist=mat)
    assert np.isinf(inst.dist[1, 0])
