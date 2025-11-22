# main.py
import numpy as np
import matplotlib.pyplot as plt
from defense import MultiMetricDefense
from fl_system import FederatedLearningSystem, FLConfig, DefenseConfig, AttackConfig
import argparse
import os
from matplotlib.lines import Line2D
from matplotlib import font_manager

def _setup_zh_font():
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "NSimSun",
        "Arial Unicode MS"
    ]
    for name in candidates:
        try:
            path = font_manager.findfont(name, fallback_to_default=False)
            if os.path.exists(path):
                plt.rcParams['font.family'] = name
                plt.rcParams['font.sans-serif'] = [name]
                plt.rcParams['axes.unicode_minus'] = False
                return
        except Exception:
            pass
    plt.rcParams['axes.unicode_minus'] = False

_setup_zh_font()

def run_once(attack_cfg, defense_cfg, fl_cfg, label):
    defense = MultiMetricDefense(
        num_clients=fl_cfg.num_clients_per_round,
        selection_ratio=defense_cfg.selection_ratio,
        global_lr=defense_cfg.global_lr
    )
    system = FederatedLearningSystem(fl_cfg, defense, attack_cfg)
    history = system.train()
    return label, history

def plot_compare(histories, attack_type, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(12, 8))
    ax1 = plt.subplot(2, 2, 1)
    for label, h in histories:
        r = range(1, len(h["main_acc"]) + 1)
        ax1.plot(list(r), h["main_acc"], label=f"{label}")
    ax1.axhline(y=86, color='gray', linestyle='--', label="良性基线")
    ax1.set_title(f"主任务准确率对比 ({attack_type})")
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(True)
    ax1.legend()

    ax2 = plt.subplot(2, 2, 2)
    for label, h in histories:
        r = range(1, len(h["backdoor_acc"]) + 1)
        ax2.plot(list(r), h["backdoor_acc"], label=f"{label}")
    ax2.set_title("后门成功率对比")
    ax2.set_ylabel("Attack Success (%)")
    ax2.grid(True)
    ax2.legend()

    ax3 = plt.subplot(2, 2, 3)
    for label, h in histories:
        r = range(1, len(h["selected_total"]) + 1)
        ratio = [m / t if t > 0 else 0 for m, t in zip(h["selected_malicious"], h["selected_total"])]
        ax3.plot(list(r), ratio, label=f"{label}")
    ax3.set_title("被选中恶意比例对比")
    ax3.set_xlabel("Communication Round")
    ax3.set_ylabel("Ratio")
    ax3.grid(True)
    ax3.legend()

    ax4 = plt.subplot(2, 2, 4)
    for label, h in histories:
        r = range(1, len(h["selected_total"]) + 1)
        ax4.plot(list(r), h["selected_total"], label=f"{label}")
    ax4.set_title("聚合客户端数量对比")
    ax4.set_xlabel("Communication Round")
    ax4.set_ylabel("Count")
    ax4.grid(True)
    ax4.legend()

    plt.tight_layout()
    plt.savefig(f"{save_dir}/{attack_type}_compare.png", dpi=300)
    plt.show()

def plot_results(history, attack_type, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    rounds = range(1, len(history["main_acc"]) + 1)

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.plot(rounds, history["main_acc"], label="Main Task Acc", color="blue")
    plt.axhline(y=86, color='gray', linestyle='--', label="Benign Baseline (~86%)")
    plt.title(f"Main Task Accuracy ({attack_type})")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 2)
    plt.plot(rounds, history["backdoor_acc"], label="Backdoor Acc", color="red")
    plt.title("Backdoor Success Rate")
    plt.ylabel("Attack Success (%)")
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 3)
    ratio = [m / t if t > 0 else 0 for m, t in zip(history["selected_malicious"], history["selected_total"])]
    plt.plot(rounds, ratio, label="Malicious Selected Ratio", color="purple")
    plt.title("Proportion of Malicious Clients Selected")
    plt.xlabel("Communication Round")
    plt.ylabel("Ratio")
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 4)
    plt.plot(rounds, history["selected_total"], label="Benign Clients Selected", color="green")
    plt.title("Number of Clients Used for Aggregation")
    plt.xlabel("Communication Round")
    plt.ylabel("Count")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(f"{save_dir}/{attack_type}_defense_result.png", dpi=300)
    plt.show()

    print(f"\n最终结果 ({attack_type}):")
    print(f"主任务准确率 (MA): {history['main_acc'][-1]:.2f}%")
    print(f"后门攻击成功率 (BA): {history['backdoor_acc'][-1]:.2f}%")

def plot_process_icons(history, attack_type, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    if "round_details" not in history or len(history["round_details"]) == 0:
        return
    d = history["round_details"][-1]
    K = len(d["selected_client_ids"]) if "selected_client_ids" in d else len(d["is_malicious"]) if "is_malicious" in d else 0
    if K == 0:
        return
    scores = d["scores"]
    benign_indices = set(d["benign_indices"])
    is_mal = d["is_malicious"]
    weights = d.get("weights", [0.0] * len(scores))
    client_ids = d.get("selected_client_ids", list(range(len(scores))))
    ma_last = history["main_acc"][-1] if len(history["main_acc"]) else 0
    ba_last = history["backdoor_acc"][-1] if len(history["backdoor_acc"]) else 0
    cols = min(10, K)
    rows = (K + cols - 1) // cols
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(2, 2, 1)
    xs = []
    ys = []
    colors = []
    for i in range(K):
        r = i // cols
        c = i % cols
        xs.append(c)
        ys.append(rows - 1 - r)
        colors.append("green" if is_mal[i] == 0 else "red")
    lw = [2 if i in benign_indices else 0.8 for i in range(K)]
    ax1.scatter(xs, ys, s=400, c=colors, marker="o", edgecolors="black", linewidths=lw)
    for i in range(K):
        r = i // cols
        c = i % cols
        x = c
        y = rows - 1 - r
        if i in benign_indices:
            ax1.text(x, y, "+", ha="center", va="center", fontsize=14, color="white")
        elif is_mal[i] == 1:
            ax1.text(x, y, "x", ha="center", va="center", fontsize=14, color="white")
    ax1.set_xticks([])
    ax1.set_yticks([])
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Benign', markerfacecolor='green', markersize=10),
        Line2D([0], [0], marker='o', color='w', label='Malicious', markerfacecolor='red', markersize=10),
        Line2D([0], [0], marker='o', color='w', label='Selected', markerfacecolor='gray', markeredgecolor='black', markersize=0),
        Line2D([0], [0], marker='o', color='w', label='✓ selected', markerfacecolor='none', markersize=0)
    ]
    ax1.set_title("客户端状态图标")

    ax2 = fig.add_subplot(2, 2, 2)
    bar_colors = ["red" if is_mal[i] == 1 else "green" for i in range(K)]
    ax2.bar(range(K), scores, color=bar_colors)
    for i in range(K):
        if i in benign_indices:
            ax2.text(i, scores[i], "★", ha="center", va="bottom", fontsize=12, color="black")
    ax2.set_title("白化评分与选择")
    ax2.set_xlabel("客户端序号")
    ax2.set_ylabel("得分")

    ax3 = fig.add_subplot(2, 1, 2)
    sel_mal = sum(is_mal[i] for i in benign_indices)
    p_eff = len(benign_indices)/K if K else 0
    update_norm = d.get("update_norm", 0.0)
    topk = sorted(range(K), key=lambda i: scores[i])[:len(benign_indices)]
    text_lines = [
        f"客户端数: {K}",
        f"选择比例: {p_eff:.2f}",
        f"良性选择: {len(benign_indices)} = {sorted(list(benign_indices))}",
        f"选中恶意: {sel_mal}",
        f"Top-{len(benign_indices)}(按分数): {topk}",
        f"更新范数: {update_norm:.3f}",
        f"主任务准确率: {ma_last:.2f}%",
        f"后门成功率: {ba_last:.2f}%"
    ]
    y = 0.9
    for t in text_lines:
        ax3.text(0.05, y, t, fontsize=12, transform=ax3.transAxes)
        y -= 0.08
    ax3.axis('off')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{attack_type}_process_icons.png", dpi=300)
    plt.show()

def plot_process_icons_compare(histories, attack_type, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    for _, h in histories:
        if "round_details" not in h or len(h["round_details"]) == 0:
            return
    fig = plt.figure(figsize=(18, 10))
    for idx, (label, h) in enumerate(histories):
        d = h["round_details"][-1]
        K = len(d["selected_client_ids"]) if "selected_client_ids" in d else len(d["is_malicious"]) if "is_malicious" in d else 0
        if K == 0:
            continue
        scores = d["scores"]
        benign_indices = set(d["benign_indices"])
        is_mal = d["is_malicious"]
        weights = d.get("weights", [0.0]*K)
        client_ids = d.get("selected_client_ids", list(range(K)))
        ma_last = h["main_acc"][-1] if len(h["main_acc"]) else 0
        ba_last = h["backdoor_acc"][-1] if len(h["backdoor_acc"]) else 0
        sel_mal = sum(is_mal[i] for i in benign_indices)
        cols = min(10, K)
        rows = (K + cols - 1) // cols
        ax1 = fig.add_subplot(2, 3, idx + 1)
        xs = []
        ys = []
        colors = []
        for i in range(K):
            r = i // cols
            c = i % cols
            xs.append(c)
            ys.append(rows - 1 - r)
            colors.append("green" if is_mal[i] == 0 else "red")
        lw = [2 if i in benign_indices else 0.8 for i in range(K)]
        ax1.scatter(xs, ys, s=300, c=colors, marker="o", edgecolors="black", linewidths=lw)
        for i in range(K):
            r = i // cols
            c = i % cols
            x = c
            y = rows - 1 - r
            if i in benign_indices:
                ax1.text(x, y, "+", ha="center", va="center", fontsize=12, color="white")
            elif is_mal[i] == 1:
                ax1.text(x, y, "x", ha="center", va="center", fontsize=12, color="white")
            
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_title(f"{label} 客户端图标")
        ax1.text(0.02, 0.95,
                 f"特征: {K} 客户端\n良性选择: {len(benign_indices)}\n选中恶意: {sel_mal}\n主任务: {ma_last:.2f}%\n后门: {ba_last:.2f}%",
                 transform=ax1.transAxes, fontsize=10, va="top")

        ax2 = fig.add_subplot(2, 3, idx + 4)
        bar_colors = ["red" if is_mal[i] == 1 else "green" for i in range(K)]
        ax2.bar(range(K), scores, color=bar_colors)
        for i in range(K):
            if i in benign_indices:
                ax2.text(i, scores[i], "★", ha="center", va="bottom", fontsize=10, color="black")
        ax2.set_title(f"{label} 白化评分")
        ax2.set_xlabel("客户端序号")
        ax2.set_ylabel("得分")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{attack_type}_process_icons_compare.png", dpi=300)
    plt.show()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack", type=str, default="edge_case_pgd",
                        choices=["none", "model_replacement", "pgd", "edge_case_pgd", "dba"])
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    fl_config = FLConfig(num_rounds=150, model_dim=10000)
    defense_config = DefenseConfig(selection_ratio=0.3)

    attack_config = None
    if args.attack != "none":
        attack_config = AttackConfig(
            num_attackers=4,
            attack_type=args.attack,
            attack_interval=1
        )

    if args.compare:
        base_attack = None
        if args.attack != "none":
            base_attack = AttackConfig(
                num_attackers=attack_config.num_attackers,
                attack_type=args.attack,
                attack_interval=attack_config.attack_interval,
                projection_norm=attack_config.projection_norm,
                edge_case_strength=attack_config.edge_case_strength
            )
        base_defense = DefenseConfig(selection_ratio=defense_config.selection_ratio, global_lr=defense_config.global_lr)
        base_label, base_history = run_once(base_attack, base_defense, fl_config, "基线")

        strong_attack = None
        if args.attack != "none":
            strong_attack = AttackConfig(
                num_attackers=10,
                attack_type=args.attack,
                attack_interval=1,
                projection_norm=10.0,
                edge_case_strength=50.0
            )
        strong_defense = DefenseConfig(selection_ratio=defense_config.selection_ratio, global_lr=defense_config.global_lr)
        sa_label, sa_history = run_once(strong_attack, strong_defense, fl_config, "增强攻击")

        weak_attack = base_attack
        weak_defense = DefenseConfig(selection_ratio=1.0, global_lr=defense_config.global_lr)
        wd_label, wd_history = run_once(weak_attack, weak_defense, fl_config, "削弱防御")

        plot_compare([(base_label, base_history), (sa_label, sa_history), (wd_label, wd_history)],
                     attack_type=args.attack if args.attack != "none" else "no_attack")
        plot_process_icons_compare([(base_label, base_history), (sa_label, sa_history), (wd_label, wd_history)],
                                   attack_type=args.attack if args.attack != "none" else "no_attack")
    else:
        defense = MultiMetricDefense(
            num_clients=fl_config.num_clients_per_round,
            selection_ratio=defense_config.selection_ratio,
            global_lr=defense_config.global_lr
        )
        system = FederatedLearningSystem(fl_config, defense, attack_config)
        history = system.train()

        plot_results(history, attack_type=args.attack if args.attack != "none" else "no_attack")
        plot_process_icons(history, attack_type=args.attack if args.attack != "none" else "no_attack")

if __name__ == "__main__":
    main()

