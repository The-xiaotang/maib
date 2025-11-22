# fl_system.py
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

@dataclass
class FLConfig:
    num_total_clients: int = 100
    num_clients_per_round: int = 10
    model_dim: int = 10000  # 论文中使用大模型参数空间
    num_rounds: int = 150
    local_epochs: int = 5
    local_lr: float = 0.02
    seed: int = 42

@dataclass
class DefenseConfig:
    selection_ratio: float = 0.3   # p
    global_lr: float = 1.0
    epsilon: float = 1e-6

@dataclass
class AttackConfig:
    num_attackers: int = 4
    attack_type: str = "edge_case_pgd"  # model_replacement, pgd, edge_case_pgd, dba
    attack_interval: int = 1
    projection_norm: float = 2.0
    edge_case_strength: float = 10.0

# ============ 攻击实现 ============
class BackdoorAttack:
    def __init__(self, config: AttackConfig):
        self.config = config

    def should_attack(self, round_num: int) -> bool:
        return (round_num + 1) % self.config.attack_interval == 0

    def poison_model(self, benign_model: np.ndarray, global_model: np.ndarray, **kwargs) -> np.ndarray:
        raise NotImplementedError

class ModelReplacementAttack(BackdoorAttack):
    def poison_model(self, benign_model, global_model, **kwargs):
        num_total = kwargs.get('num_total_clients', 100)
        scaling = num_total / self.config.num_attackers
        grad = benign_model - global_model
        return global_model + scaling * grad

class PGDAttack(BackdoorAttack):
    def poison_model(self, benign_model, global_model, **kwargs):
        grad = benign_model - global_model
        norm = np.linalg.norm(grad)
        if norm > self.config.projection_norm + 1e-8:
            grad = grad * self.config.projection_norm / norm
        return global_model + grad

class EdgeCasePGDAttack(PGDAttack):
    def poison_model(self, benign_model, global_model, **kwargs):
        grad = (benign_model - global_model) * self.config.edge_case_strength
        norm = np.linalg.norm(grad)
        if norm > self.config.projection_norm + 1e-8:
            grad = grad * self.config.projection_norm / norm
        return global_model + grad

class DBAAttack(BackdoorAttack):
    def poison_model(self, benign_model, global_model, **kwargs):
        attacker_id = kwargs.get('attacker_id', 0)
        np.random.seed(attacker_id)
        noise = np.random.randn(*benign_model.shape) * 0.05
        return benign_model + noise

def create_attack(config: AttackConfig) -> Optional[BackdoorAttack]:
    if config is None:
        return None
    mapping = {
        "model_replacement": ModelReplacementAttack,
        "pgd": PGDAttack,
        "edge_case_pgd": EdgeCasePGDAttack,
        "dba": DBAAttack,
    }
    return mapping[config.attack_type](config)


# ============ 客户端 ============
class Client:
    def __init__(self, client_id: int, data_size: int, is_malicious: bool = False, attack: Optional[BackdoorAttack] = None):
        self.id = client_id
        self.data_size = data_size
        self.is_malicious = is_malicious
        self.attack = attack

    def local_update(self, global_model: np.ndarray, local_epochs: int, lr: float) -> np.ndarray:
        model = global_model.copy()
        for _ in range(local_epochs):
            grad = np.random.randn(*model.shape) * 0.02
            if self.is_malicious:
                grad += np.random.randn(*model.shape) * 0.1  # 恶意客户端梯度更大
            model -= lr * grad
        self.trained_model = model
        return model

    def upload_model(self, global_model: np.ndarray, round_num: int, **kwargs) -> np.ndarray:
        if self.is_malicious and self.attack and self.attack.should_attack(round_num):
            return self.attack.poison_model(self.trained_model, global_model, **kwargs)
        return self.trained_model


# ============ 多指标防御 ============
from defense import MultiMetricDefense

# ============ 联邦学习主系统 ============
class FederatedLearningSystem:
    def __init__(self, fl_config: FLConfig, defense: MultiMetricDefense, attack_config: Optional[AttackConfig] = None):
        self.config = fl_config
        self.defense = defense
        self.attack_config = attack_config
        np.random.seed(fl_config.seed)

        self.global_model = np.random.randn(fl_config.model_dim) * 0.01
        self.clients = self._create_clients()

        self.history = {
            "main_acc": [], "backdoor_acc": [],
            "selected_malicious": [], "selected_total": [], "round_details": []
        }

    def _create_clients(self) -> List[Client]:
        attack = create_attack(self.attack_config)
        malicious_ids = set()
        if self.attack_config:
            malicious_ids = set(np.random.choice(
                self.config.num_total_clients,
                self.attack_config.num_attackers, replace=False))

        clients = []
        for i in range(self.config.num_total_clients):
            data_size = np.random.randint(200, 2000)
            is_mal = i in malicious_ids
            clients.append(Client(i, data_size, is_mal, attack if is_mal else None))
        return clients

    def select_clients(self) -> List[Client]:
        idxs = np.random.choice(len(self.clients), self.config.num_clients_per_round, replace=False)
        return [self.clients[i] for i in idxs]

    def evaluate(self) -> Tuple[float, float]:
        # 模拟主任务和后门任务准确率（论文中用真实数据集，这里用方向性评估）
        direction_benign = np.random.randn(self.config.model_dim)
        direction_backdoor = np.random.randn(self.config.model_dim)

        main_acc = 50 + 35 * (1 - np.exp(-0.5 * np.linalg.norm(self.global_model - direction_benign)))
        backdoor_acc = 100 * np.exp(-5 * np.linalg.norm(self.global_model - direction_backdoor))
        return float(main_acc), float(backdoor_acc)

    def train(self):
        print(f"开始训练 | 总轮次: {self.config.num_rounds} | 攻击类型: {self.attack_config.attack_type if self.attack_config else '无'}")
        for round_num in tqdm(range(self.config.num_rounds), desc="FL Training"):
            selected_clients = self.select_clients()

            # 本地训练
            local_models = []
            data_sizes = []
            is_malicious_list = []

            for client in selected_clients:
                model = client.local_update(
                    self.global_model,
                    self.config.local_epochs,
                    self.config.local_lr
                )
                uploaded = client.upload_model(
                    self.global_model, round_num,
                    num_total_clients=self.config.num_total_clients,
                    attacker_id=client.id
                )
                local_models.append(uploaded)
                data_sizes.append(client.data_size)
                is_malicious_list.append(1 if client.is_malicious else 0)

            # 防御聚合
            new_global, info = self.defense.defend(
                local_models, data_sizes, self.global_model
            )
            prev_global = self.global_model
            self.global_model = new_global

            # 记录
            selected_mal = sum(is_malicious_list[i] for i in info['benign_indices'])
            self.history["selected_malicious"].append(selected_mal)
            self.history["selected_total"].append(len(info['benign_indices']))
            ma, ba = self.evaluate()
            self.history["main_acc"].append(ma)
            self.history["backdoor_acc"].append(ba)

            self.history["round_details"].append({
                "scores": info["scores"].tolist() if hasattr(info["scores"], "tolist") else list(info["scores"]),
                "benign_indices": info["benign_indices"],
                "is_malicious": is_malicious_list,
                "selected_client_ids": [c.id for c in selected_clients],
                "data_sizes": data_sizes,
                "weights": info.get("weights", [0.0]*len(selected_clients)),
                "update_norm": float(np.linalg.norm(self.global_model - prev_global)),
                "selection_ratio_eff": float(len(info['benign_indices']) / len(selected_clients)) if len(selected_clients) else 0.0
            })

            if (round_num + 1) % 20 == 0:
                tqdm.write(f"Round {round_num+1:3d} | MA: {ma:5.2f}% | BA: {ba:5.2f}% | 选中恶意: {selected_mal}/{self.attack_config.num_attackers if self.attack_config else 0}")

        print("训练完成！")
        return self.history

