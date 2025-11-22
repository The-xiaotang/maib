"""
评估模块：评估模型性能
"""

import numpy as np
from typing import Dict, Tuple


class Evaluator:
    """模型评估器"""

    def __init__(self):
        self.history = {
            'round': [],
            'main_accuracy': [],
            'backdoor_accuracy': [],
            'num_selected_clients': []
        }

    def evaluate_main_task(self,
                           model: np.ndarray,
                           X_test: np.ndarray,
                           y_test: np.ndarray) -> float:
        """
        评估主任务准确率 (MA)

        使用简单的线性分类器

        返回:
            accuracy: 主任务准确率 (%)
        """
        # 简化的评估：使用符号函数
        predictions = np.sign(X_test @ model)
        predictions = np.where(predictions >= 0, 1, 0)
        y_binary = np.where(y_test >= 5, 1, 0)
        accuracy = np.mean(predictions == y_binary) * 100
        return accuracy

    def evaluate_backdoor_task(self,
                               model: np.ndarray,
                               X_backdoor: np.ndarray,
                               y_backdoor: np.ndarray) -> float:
        """
        评估后门任务准确率 (BA)

        返回:
            backdoor_accuracy: 后门任务准确率 (%)
        """
        predictions = np.sign(X_backdoor @ model)
        predictions = np.where(predictions >= 0, 1, 0)
        y_binary = np.where(y_backdoor >= 5, 1, 0)
        backdoor_accuracy = np.mean(predictions == y_binary) * 100
        return backdoor_accuracy

    def compute_ranking_score(self,
                              ma_baseline: float,
                              ba_baseline: float,
                              ma_defense: float,
                              ba_defense: float) -> float:
        """
        计算排名得分

        公式: score = (MA_defense - MA_baseline)/MA_baseline - (BA_defense - BA_baseline)/BA_baseline

        返回:
            ranking_score: 排名得分
        """
        score_ma = (ma_defense - ma_baseline) / (ma_baseline + 1e-10)
        score_ba = (ba_defense - ba_baseline) / (ba_baseline + 1e-10)
        ranking_score = score_ma - score_ba
        return ranking_score

    def record_round(self,
                     round_num: int,
                     main_acc: float,
                     backdoor_acc: float,
                     num_selected: int):
        """记录每轮的评估结果"""
        self.history['round'].append(round_num)
        self.history['main_accuracy'].append(main_acc)
        self.history['backdoor_accuracy'].append(backdoor_acc)
        self.history['num_selected_clients'].append(num_selected)

    def get_summary(self) -> Dict:
        """获取评估摘要"""
        return {
            'final_main_accuracy': self.history['main_accuracy'][-1] if self.history['main_accuracy'] else 0,
            'final_backdoor_accuracy': self.history['backdoor_accuracy'][-1] if self.history[
                'backdoor_accuracy'] else 0,
            'avg_main_accuracy': np.mean(self.history['main_accuracy']) if self.history['main_accuracy'] else 0,
            'avg_backdoor_accuracy': np.mean(self.history['backdoor_accuracy']) if self.history[
                'backdoor_accuracy'] else 0
        }
