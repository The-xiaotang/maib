"""
配置文件：包含所有超参数和系统配置
"""


class Config:
    """全局配置类"""

    # 联邦学习基础配置
    NUM_TOTAL_CLIENTS = 100
    NUM_CLIENTS_PER_ROUND = 10
    NUM_ROUNDS = 150
    MODEL_DIM = 1000  # 模型参数维度

    # 防御配置
    SELECTION_RATIO = 0.3  # p参数：选择用于聚合的客户端比例
    GLOBAL_LR = 1.0  # 全局学习率 η

    # 攻击配置
    NUM_ATTACKERS = 1  # 每轮攻击者数量
    ATTACK_TYPE = 'edge_case_pgd'  # 'model_replacement', 'pgd', 'edge_case_pgd', 'dba'
    ATTACK_INTERVAL = 10  # 攻击间隔

    # 模型替换攻击参数
    MODEL_REPLACEMENT_SCALING = NUM_TOTAL_CLIENTS / NUM_ATTACKERS

    # PGD攻击参数
    PGD_PROJECTION_NORM = 2.0
    EDGE_CASE_STRENGTH = 5.0

    # 数据配置
    DATA_DISTRIBUTION = 'non_iid'  # 'iid' 或 'non_iid'
    NON_IID_ALPHA = 0.5  # Dirichlet分布参数，越小non-IID程度越高

    # 客户端数据大小范围
    MIN_DATA_SIZE = 100
    MAX_DATA_SIZE = 1000

    # 本地训练配置
    LOCAL_EPOCHS_BENIGN = 2
    LOCAL_EPOCHS_ATTACKER = 5
    LOCAL_BATCH_SIZE = 64
    LOCAL_LR = 0.02

    # 评估配置
    EVAL_INTERVAL = 10  # 每隔多少轮评估一次

    # 随机种子
    RANDOM_SEED = 42

    # 日志配置
    VERBOSE = True
    LOG_FILE = 'training.log'
