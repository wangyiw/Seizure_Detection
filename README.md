
DTNet：基于时空卷积神经网络的癫痫发作检测

### 项目简介
本仓库实现了一套 **基于多通道 EEG 的癫痫发作检测与分析框架**，核心包括：
- **DTNet/多尺度时空卷积神经网络**：结合时域卷积、频域卷积和图卷积建模脑电信号的时空依赖；  
- **通道选择（Channel Selection）**：基于特征选择与统计指标（如 Fisher Score）自动筛选关键脑电通道；  
- **知识蒸馏（Knowledge Distillation）**：在保持精度的前提下压缩模型参数、提升推理效率；  
- **多种训练配置与可视化脚本**：支持单患者 / 跨患者、多任务训练以及结果可视化（混淆矩阵、t-SNE 等）。

适用于基于 CHB-MIT、SIENA 等公开 EEG 数据集的癫痫发作检测算法研究与复现。

### 目录结构（部分）
- `data/`：数据目录（CHBMIT、SIENA 等，默认为本地数据，不会推送到远程）；  
- `dataLoad/`：数据加载与预处理（`EEGDataset.py` 等）；  
- `dataProcess/`、`data_process_pro/`：原始 EEG 预处理、特征提取、跨患者/LOOCV 数据划分脚本；  
- `CS/`：通道选择相关代码（`channel_selection/`、`skfeature/` 等）；  
- `EEG_model/`、`model.py`：模型结构实现（多尺度卷积、图卷积、注意力等）；  
- `train/`、`train_loocv/`、`train_mtask/`、`train_stable/`：不同训练/验证配置脚本；  
- `model_demo/`、`model_demo_abexp/`：不同网络结构与消融实验 Demo；  
- `AAA_plots_dlw/`、`images/`、`modelStat*`、`pictures_plots/`：结果可视化脚本与输出图片；  
- `visualization.py`：统一的模型结果可视化与统计脚本。

### 环境依赖
- Python >= 3.8  
- 建议使用 Conda 或 venv 创建独立环境

常用依赖（根据实际环境调整）：
- `numpy`, `scipy`, `pandas`  
- `torch`, `torchvision`, `torchaudio`  
- `scikit-learn`, `matplotlib`, `seaborn`  
- `mne`（如需 EEG 可视化与通道映射）

> 说明：仓库中 `requirement.txt` 目前留空，建议根据你本地已验证可跑通的环境补充精确版本后再分享给他人。

### 数据准备
1. 从官方渠道下载 EEG 数据集（如 CHB-MIT、SIENA），按以下结构放置：  
   - `data/CHBMIT/...`  
   - `data/SIENA/...`  
2. 使用 `dataProcess/` 或 `data_process_pro/` 中对应脚本进行预处理与数据划分，例如：  
   - CHB-MIT 全量预处理：`data_process_pro/processing_all.py`  
   - 预兆/发作前阶段处理：`dataProcess/preprocessing_preitcal.py`、`data_process_pro/processing_pre.py`  
3. 通道选择（可选）：在 `CS/channel_selection/` 下运行相应脚本，得到最优通道子集。

### 训练与评估
下面给出一个典型的训练流程示例（以 LOOCV 为例，仅作参考）：

1. 确保数据已按要求预处理并生成 `.npy` 或中间特征文件；  
2. 选择训练脚本，例如：  
   - `train_loocv/loader_kfold.py`：K 折 / 留一交叉验证的数据加载；  
   - `train/train_val_loo.py`：留一验证训练脚本（如存在）；  
3. 在命令行中执行（示例）：
   ```bash
   python train_loocv/your_train_script.py \
     --dataset CHBMIT \
     --patient CHB01 \
     --device cuda:0
   ```
4. 训练完成后，可使用：  
   - `visualization.py` 或 `train_loocv/modelStat_cw/...` 脚本查看混淆矩阵、损失/准确率曲线；  
   - `AAA_plots_dlw/` 中的脚本进行结果绘图与论文插图生成。

> 具体可执行脚本与参数以各文件内注释为准，建议先从 `train/` 和 `train_loocv/` 中相对简单的脚本入手。

### 通道选择与知识蒸馏（高级用法）
- **通道选择**：  
  - 在 `CS/channel_selection/` 与 `data_process_pro/channel_selection.py` 中实现；  
  - 支持基于 Fisher Score 等特征选择方法，自动筛选最具区分度的 EEG 通道。  
- **知识蒸馏**：  
  - 在 `train/train_KD/`、`train/train_visualization.py` 等脚本中体现；  
  - 使用大模型作为 teacher，将知识迁移到轻量 student 模型，以减少参数量与推理时间。

### 可视化
- 原始/预处理后的 EEG 波形：`AAA_plots_dlw/eeg_wave.py`、`seizure_edf.py` 等；  
- 特征空间可视化（t-SNE 等）：`AAA_plots_dlw/seizure_tsne.py`、`modelStat_new_*` 中的 tsne 图；  
- 结果对比与消融图：`images/`、`pictures_plots/` 与 `AAA_plots_dlw/` 下多个绘图脚本。

### 注意事项
- 仓库已在 `.gitignore` 中忽略 `data/`、大体积图片与中间结果，避免推送原始数据。  
- 若你在本地修改或新增了训练脚本，建议同步更新本 `README.md` 中的使用说明。  
- 本项目主要用于学术研究与算法验证，请在使用相关公开数据集时遵守其许可协议。

### 致谢
本项目依托公开 EEG 数据集（如 CHB-MIT、SIENA 等）以及大量已有癫痫检测研究工作，在此对相关开源社区与研究者表示感谢。若本仓库对你的工作有帮助，欢迎 Star 或在论文中引用。
'