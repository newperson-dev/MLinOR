"""数据层：距离矩阵与实例。"""

from .distance import (
    DistanceProvider,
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
from .instances import (
    DISTRIBUTIONS,
    build_batch,
    build_instances,
    load_instances,
    make_eval_set,
    save_instances,
    stack_coords,
    stack_dist,
    to_torch,
)

__all__ = [
    'DistanceProvider',
    'EuclideanProvider',
    'TSPLIBEUC2DProvider',
    'ManhattanProvider',
    'PNormProvider',
    'ExplicitMatrixProvider',
    'RoadMatrixProvider',
    'TSPInstance',
    'available_providers',
    'make_provider',
    'DISTRIBUTIONS',
    'build_batch',
    'build_instances',
    'make_eval_set',
    'save_instances',
    'load_instances',
    'stack_coords',
    'stack_dist',
    'to_torch',
]
