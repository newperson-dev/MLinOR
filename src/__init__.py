"""MLinOR：机器学习在运筹学中的应用。

模块地图：
    config          配置加载（yaml + inherits + 命令行覆盖）
    utils           随机种子、设备选择等通用小工具
    data.distance   距离矩阵提供者（可插拔）、TSPInstance（唯一的 cost 真源）
    data.instances  实例生成、固定种子测试集、缓存
"""

__version__ = '0.1.0'
