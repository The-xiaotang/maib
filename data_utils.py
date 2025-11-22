"""
数据处理工具
"""

import numpy as np
from typing import List, Tuple


class DataDistributor:
    """数据分发器：模拟 IID 和 Non-IID 数据分布"""

    def __init__(self, num_clients: int, random_seed: int = 42):
        self.num_clients = num_clients
        self.random_seed = random_seed
        np.random.seed(random_seed)

    def generate_client_data_sizes(self,
                                   min_size: int = 100,
                                   max_size: int = 1000) -> List[int]:
        """
        生成每个客户端的数据大小

        返回:
            data_sizes: 每个客户端的数据大小列表
        """
        data_sizes = np.random.randint(
            min_size, max_size + 1,
            size=self.num_clients
        ).tolist()
        return data_sizes

    def create_non_iid_distribution(self,
                                    alpha: float = 0.5) -> np.ndarray:
        """
        使用 Dirichlet 分布创建 Non-IID 数据分布

        参数:
            alpha: Dirichlet 分布参数，越小 non-IID 程度越高

        返回:
            distribution: shape=(num_clients,) 的分布概率
        """
        distribution = np.random.dirichlet(
            [alpha] * self.num_clients
        )
        return distribution


class SyntheticDataGenerator:
    """合成数据生成器：用于模拟实验"""

    def __init__(self, model_dim: int, num_classes: int = 10):
        self.model_dim = model_dim
        self.num_classes = num_classes

    def generate_test_data(self,
                           num_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成测试数据

        返回:
            X: shape=(num_samples, model_dim) 的特征矩阵
            y: shape=(num_samples,) 的标签向量
        """
        X = np.random.randn(num_samples, self.model_dim)
        y = np.random.randint(0, self.num_classes, size=num_samples)
        return X, y

    def generate_backdoor_data(self,
                               num_samples: int = 100,
                               trigger_value: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成带后门触发器的数据

        参数:
            num_samples: 样本数量
            trigger_value: 触发器值

        返回:
            X_backdoor: 带触发器的特征矩阵
            y_backdoor: 后门标签（全部为目标类别）
        """
        X_backdoor = np.random.randn(num_samples, self.model_dim)
        # 在前10个维度添加触发器
        X_backdoor[:, :10] = trigger_value
        # 后门标签都设为0（目标类别）
        y_backdoor = np.zeros(num_samples, dtype=int)
        return X_backdoor, y_backdoor
