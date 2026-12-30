"""随机距离矩阵生成器的测试。"""

import numpy as np

from src.data.instances import random_matrix_instances


def test_random_matrix_is_symmetric_and_zero_diagonal():
    inst = random_matrix_instances(n=20, num=1, seed=0)[0]

    assert inst.coords is None
    assert inst.dist.shape == (20, 20)
    assert np.allclose(inst.dist, inst.dist.T)
    assert np.all(np.diag(inst.dist) == 0.0)
    assert inst.dist.min() >= 0.0
    assert inst.dist.max() <= 1.0


def test_random_matrix_is_deterministic():
    a = random_matrix_instances(n=15, num=2, seed=7)
    b = random_matrix_instances(n=15, num=2, seed=7)
    assert np.array_equal(a[0].dist, b[0].dist)
    assert np.array_equal(a[1].dist, b[1].dist)
    assert a[0].name == 'random-matrix-n15-seed7-0'


def test_random_matrix_usually_violates_triangle_inequality():
    dist = random_matrix_instances(n=50, num=1, seed=13)[0].dist
    n = len(dist)
    violations = 0
    for i in range(min(n, 8)):
        for j in range(i + 1, min(n, 8)):
            for k in range(j + 1, min(n, 8)):
                if dist[i, j] > dist[i, k] + dist[k, j] or dist[i, k] > dist[i, j] + dist[j, k]:
                    violations += 1
    assert violations > 0, '随机值一般不是度量（这正是它的用途）'
