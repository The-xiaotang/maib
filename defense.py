"""
多指标自适应防御机制
"""

import numpy as np
from typing import List, Tuple, Dict


class MultiMetricDefense:
    """
    多指标自适应防御算法
    基于曼哈顿距离、欧几里得距离和余弦相似度的联邦学习后门防御
    """

    def __init__(self,
                 num_clients: int,
                 selection_ratio: float = 0.3,
                 global_lr: float = 1.0):
        """
        初始化防御系统

        参数:
            num_clients: 每轮参与的客户端数量
            selection_ratio: 选择用于聚合的梯度比例 p
            global_lr: 全局学习率 η
        """
        self.num_clients = num_clients
        self.selection_ratio = selection_ratio
        self.global_lr = global_lr

    def compute_gradient_features(self,
                                  client_models: List[np.ndarray],
                                  global_model: np.ndarray) -> np.ndarray:
        """
        计算梯度特征（三个距离指标）

        参数:
            client_models: 客户端本地模型列表
            global_model: 全局模型

        返回:
            features: shape=(K, 3) 的特征矩阵 (x_Man, x_Eul, x_Cosine)
        """
        K = len(client_models)
        features = np.zeros((K, 3))

        for i in range(K):
            gradient = client_models[i] - global_model

            # 1. 曼哈顿距离 (L1 范数)
            x_man = np.sum(np.abs(gradient))

            # 2. 欧几里得距离 (L2 范数)
            x_eul = np.linalg.norm(gradient)

            # 3. 余弦相似度
            dot_product = np.dot(global_model.flatten(), client_models[i].flatten())
            norm_product = (np.linalg.norm(global_model) *
                            np.linalg.norm(client_models[i]))
            x_cosine = dot_product / (norm_product + 1e-10)

            features[i] = [x_man, x_eul, x_cosine]

        return features

    def compute_divergence_scores(self, features: np.ndarray) -> np.ndarray:
        """
        计算每个梯度与其他梯度的距离总和

        公式: x'^(i) = (∑|x^(i)_Man - x^(j)_Man|, ∑|x^(i)_Eul - x^(j)_Eul|, ∑|x^(i)_Cosine - x^(j)_Cosine|)

        参数:
            features: shape=(K, 3) 的原始特征矩阵

        返回:
            divergence_features: shape=(K, 3) 的差异特征矩阵
        """
        K = features.shape[0]
        divergence_features = np.zeros((K, 3))

        for i in range(K):
            for metric_idx in range(3):
                # 计算第i个客户端与所有其他客户端在该指标上的距离总和
                distance_sum = 0.0
                for j in range(K):
                    if i != j:
                        distance_sum += np.abs(
                            features[i, metric_idx] - features[j, metric_idx]
                        )
                divergence_features[i, metric_idx] = distance_sum

        return divergence_features

    def apply_whitening_transform(self,
                                  divergence_features: np.ndarray) -> np.ndarray:
        """
        应用白化变换进行动态加权

        公式: δ^(i) = √(x'^(i)^T * Σ^(-1) * x'^(i))

        参数:
            divergence_features: shape=(K, 3) 的差异特征矩阵

        返回:
            scores: shape=(K,) 的分数向量，值越小表示越"正常"
        """
        K = divergence_features.shape[0]

        # 计算协方差矩阵 Σ
        covariance_matrix = np.cov(divergence_features.T)  # shape=(3, 3)

        # 添加正则化项以确保可逆
        epsilon = 1e-6
        covariance_matrix += epsilon * np.eye(3)

        # 计算协方差矩阵的逆
        try:
            inv_covariance = np.linalg.inv(covariance_matrix)
        except np.linalg.LinAlgError:
            # 如果矩阵不可逆，使用伪逆
            inv_covariance = np.linalg.pinv(covariance_matrix)

        # 计算每个客户端的得分
        scores = np.zeros(K)
        for i in range(K):
            x_prime = divergence_features[i]
            # δ^(i) = √(x'^(i)^T * Σ^(-1) * x'^(i))
            scores[i] = np.sqrt(
                x_prime.T @ inv_covariance @ x_prime
            )

        return scores

    def select_benign_gradients(self, scores: np.ndarray) -> List[int]:
        """
        选择良性梯度（得分最低的客户端）

        参数:
            scores: shape=(K,) 的分数向量

        返回:
            benign_indices: 被选中的良性客户端索引列表
        """
        K = len(scores)
        num_selected = max(1, int(K * self.selection_ratio))

        # 选择得分最低的客户端
        benign_indices = np.argsort(scores)[:num_selected].tolist()

        return benign_indices

    def aggregate_models(self,
                         client_models: List[np.ndarray],
                         client_data_sizes: List[int],
                         benign_indices: List[int],
                         global_model: np.ndarray) -> np.ndarray:
        """
        聚合良性梯度（FedAvg）

        公式: w* = w_0 + η * (∑_{i∈B} n^(i) * (w^(i) - w_0)) / (∑_{i∈B} n^(i))

        参数:
            client_models: 所有客户端模型列表
            client_data_sizes: 每个客户端的数据集大小
            benign_indices: 被选中的良性客户端索引
            global_model: 当前全局模型

        返回:
            new_global_model: 更新后的全局模型
        """
        total_data_size = sum([client_data_sizes[i] for i in benign_indices])
        weighted_gradient_sum = np.zeros_like(global_model)
        weights = [0.0] * len(client_models)

        for idx in benign_indices:
            gradient = client_models[idx] - global_model
            weight = client_data_sizes[idx] / total_data_size if total_data_size > 0 else 0.0
            weighted_gradient_sum += weight * gradient
            weights[idx] = float(weight)

        # 更新全局模型
        new_global_model = global_model + self.global_lr * weighted_gradient_sum

        return new_global_model, weights

    def defend(self,
               client_models: List[np.ndarray],
               client_data_sizes: List[int],
               global_model: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        完整的防御流程

        参数:
            client_models: 客户端模型列表
            client_data_sizes: 客户端数据大小列表
            global_model: 当前全局模型

        返回:
            new_global_model: 更新后的全局模型
            info: 包含调试信息的字典
        """
        # 步骤1: 计算梯度特征
        features = self.compute_gradient_features(client_models, global_model)

        # 步骤2: 计算差异得分
        divergence_features = self.compute_divergence_scores(features)

        # 步骤3: 应用白化变换
        scores = self.apply_whitening_transform(divergence_features)

        # 步骤4: 选择良性梯度
        benign_indices = self.select_benign_gradients(scores)

        # 步骤5: 聚合模型
        new_global_model, weights = self.aggregate_models(
            client_models, client_data_sizes, benign_indices, global_model
        )

        # 返回调试信息
        info = {
            'features': features,
            'divergence_features': divergence_features,
            'scores': scores,
            'benign_indices': benign_indices,
            'num_selected': len(benign_indices),
            'weights': weights
        }

        return new_global_model, info
