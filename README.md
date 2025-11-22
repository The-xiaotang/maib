# 联邦学习多指标防御模拟（maib）

一个轻量级的联邦学习仿真项目，用于复现与可视化常见后门攻击（Model Replacement、PGD、Edge-Case PGD、DBA）以及一个多指标自适应防御算法（MultiMetricDefense）的效果。项目运行后自动生成对比图与过程图标，帮助理解攻击与防御的动态。

## 功能特性
- 支持多种后门攻击：`none`、`model_replacement`、`pgd`、`edge_case_pgd`、`dba`
- 多指标自适应防御：结合曼哈顿距离、欧几里得距离与余弦相似度，使用白化变换动态加权，选出更可能的良性客户端进行聚合
- 可视化对比：主任务准确率、后门成功率、选中恶意比例、聚合客户端数量四象限图
- 过程图标视图：最后一轮的客户端状态、白化评分与选择、摘要信息一目了然
- 中文字体自适应，图表标题与标签友好显示

## 快速开始
### 环境依赖
- Python 3.9+（建议）
- 依赖包：`numpy`、`matplotlib`、`tqdm`

安装依赖：
```bash
pip install numpy matplotlib tqdm
```

### 运行示例
- 单次运行（默认使用 Edge-Case PGD 攻击）：
```bash
python main.py --attack edge_case_pgd
```
生成：
- `results/edge_case_pgd_defense_result.png`
- `results/edge_case_pgd_process_icons.png`

- 对比模式（基线 / 增强攻击 / 削弱防御 三组并行对比）：
```bash
python main.py --attack edge_case_pgd --compare
```
生成：
- `results/edge_case_pgd_compare.png`
- `results/edge_case_pgd_process_icons_compare.png`

### 命令参数
- `--attack {none, model_replacement, pgd, edge_case_pgd, dba}`：选择攻击类型，默认 `edge_case_pgd`
- `--compare`：开启三组配置的效果对比与过程图标对比

如需自定义超参数，可直接修改 `main.py` 中的 `FLConfig`、`DefenseConfig` 与 `AttackConfig`，或参考 `fl_system.py` 与 `defense.py` 的实现。

## 方法简介
- 防御算法（`defense.py` 中 `MultiMetricDefense`）核心步骤：
  - 计算每个客户端相对全局模型的梯度特征：L1（曼哈顿）、L2（欧几里得）、余弦相似度
  - 计算差异得分（各指标与其他客户端的差异总和）
  - 对差异特征做白化变换，得到每个客户端的综合分数，分数越小越“正常”
  - 选取分数最低的前 `p` 比例作为良性客户端，按数据大小加权做 FedAvg 聚合
- 联邦系统（`fl_system.py`）：模拟客户端本地训练、恶意上传（基于选择的攻击策略）、防御聚合与简单的方向性评估（主任务/后门任务）

## 结果展示
> 以下图片来自 `results/` 文件夹，展示 Edge-Case PGD 场景下的示例输出。

- 防御效果四象限图（主任务准确率、后门成功率、恶意比例、聚合数量）：
  
  ![Defense Result](results/edge_case_pgd_defense_result.png)

- 最后一轮过程图标（客户端状态与白化评分）：
  
  ![Process Icons](results/edge_case_pgd_process_icons.png)

- 三组配置的整体效果对比：
  
  ![Compare](results/edge_case_pgd_compare.png)

- 三组配置的过程图标对比：
  
  ![Process Icons Compare](results/edge_case_pgd_process_icons_compare.png)

## 代码结构
- `main.py`：入口脚本与绘图函数，支持单次与对比模式
- `fl_system.py`：联邦学习主流程、攻击创建与客户端模拟、历史记录与评估
- `defense.py`：多指标自适应防御算法实现（特征提取、白化评分、选择与聚合）
- `attacks.py`：备用攻击实现（与 `fl_system.py` 中的攻击实现思路一致）
- `evaluator.py`：评估工具（示例化的主任务与后门任务评估）
- `data_utils.py`：数据分发与合成数据示例
- `results/`：运行后自动保存的图像结果

## 参考与说明
- 本项目为方向性仿真，使用合成数据与简化评估以便快速对比与可视化，数值不代表真实任务上的绝对性能
- 如需复现实验到真实数据与模型，请将本框架中的客户端训练、评估与数据处理替换为实际实现

## 许可证
- 若未另行声明，默认以开源学习用途为主。发布到 GitHub 时可根据需要添加具体许可证（如 MIT、Apache-2.0 等）。