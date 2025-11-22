"""
后门攻击实现
"""

import numpy as np
from abc import ABC, abstractmethod


class BackdoorAttack(ABC):
    """后门攻击基类"""

    def __init__(self, attack_type: str):
        self.attack_type = attack_type

    @abstractmethod
    def poison_model(self,
                     benign_model: np.ndarray,
                     global_model: np.ndarray) -> np.ndarray:
        """
        生成恶意模型

        参数:
            benign_model: 良性训练后的模型
            global_model: 全局模型

        返回:
            poisoned_model: 植入后门的模型
        """
        pass


class ModelReplacementAttack(BackdoorAttack):
    """
    模型替换攻击
    恶意梯度按比例放大以替换全局模型
    """

    def __init__(self, num_total_clients: int, num_attackers: int):
        super().__init__("model_replacement")
        self.scaling_factor = num_total_clients / num_attackers

    def poison_model(self, benign_model: np.ndarray,
                     global_model: np.ndarray) -> np.ndarray:
        """
        将恶意梯度按 N/K 比例放大
        """
        gradient = benign_model - global_model
        poisoned_gradient = gradient * self.scaling_factor
        poisoned_model = global_model + poisoned_gradient
        return poisoned_model


class PGDAttack(BackdoorAttack):
    """
    PGD 攻击（投影梯度下降）
    将梯度投影到 L2 球内以绕过基于欧几里得距离的防御
    """

    def __init__(self, projection_norm: float = 2.0):
        super().__init__("pgd")
        self.projection_norm = projection_norm

    def poison_model(self, benign_model: np.ndarray,
                     global_model: np.ndarray) -> np.ndarray:
        """
        将梯度投影到 L2 球内
        """
        gradient = benign_model - global_model
        gradient_norm = np.linalg.norm(gradient)

        # 如果梯度范数超过阈值，进行投影
        if gradient_norm > self.projection_norm:
            gradient = gradient * (self.projection_norm / gradient_norm)

        poisoned_model = global_model + gradient
        return poisoned_model


class EdgeCasePGDAttack(PGDAttack):
    """
    边缘案例 PGD 攻击
    结合边缘样本和梯度投影，是最隐蔽的攻击
    """

    def __init__(self, projection_norm: float = 2.0,
                 edge_case_strength: float = 5.0):
        super().__init__(projection_norm)
        self.attack_type = "edge_case_pgd"
        self.edge_case_strength = edge_case_strength

    def poison_model(self, benign_model: np.ndarray,
                     global_model: np.ndarray) -> np.ndarray:
        """
        针对边缘样本的强化攻击 + 梯度投影
        """
        # 边缘样本产生更大的梯度
        gradient = (benign_model - global_model) * self.edge_case_strength
        gradient_norm = np.linalg.norm(gradient)

        # 投影到 L2 球内
        if gradient_norm > self.projection_norm:
            gradient = gradient * (self.projection_norm / gradient_norm)

        poisoned_model = global_model + gradient
        return poisoned_model


class DBAAttack(BackdoorAttack):
    """
    DBA 攻击（分布式后门攻击）
    将触发器分解到不同的攻击者
    """

    def __init__(self, num_attackers: int):
        super().__init__("dba")
        self.num_attackers = num_attackers

    def poison_model(self, benign_model: np.ndarray,
                     global_model: np.ndarray) -> np.ndarray:
        """
        分解触发器的后门攻击
        """
        gradient = benign_model - global_model
        # 减小梯度使其更隐蔽
        poisoned_gradient = gradient * 0.5
        poisoned_model = global_model + poisoned_gradient
        return poisoned_model


def create_attack(attack_type: str, **kwargs) -> BackdoorAttack:
    """
    工厂函数：创建攻击实例

    参数:
        attack_type: 攻击类型
        **kwargs: 攻击参数

    返回:
        attack: 攻击实例
    """
    if attack_type == 'model_replacement':
        return ModelReplacementAttack(
            kwargs.get('num_total_clients', 100),
            kwargs.get('num_attackers', 1)
        )
    elif attack_type == 'pgd':
        return PGDAttack(
            kwargs.get('projection_norm', 2.0)
        )
    elif attack_type == 'edge_case_pgd':
        return EdgeCasePGDAttack(
            kwargs.get('projection_norm', 2.0),
            kwargs.get('edge_case_strength', 5.0)
        )
    elif attack_type == 'dba':
        return DBAAttack(
            kwargs.get('num_attackers', 1)
        )
    else:
        raise ValueError(f"Unknown attack type: {attack_type}")
