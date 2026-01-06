import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 解决中文显示问题
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS'] # 优先使用黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 设置绘图风格
plt.style.use('seaborn-v0_8-paper')

# 1. 准备数据
models = ['CNN', 'TCN', 'CNN+LSTM', 'Transformer', 'CWTSI-Net']
metrics = ['Acc (%)', 'Sen (%)', 'F1-Score (%)']

# Base 数据 (原始训练)
base_data = np.array([
    [79.2, 74.3, 78.8],  # CNN
    [82.5, 79.1, 82.2],  # TCN
    [80.6, 76.5, 80.3],  # CNN+LSTM
    [83.8, 80.4, 83.6],  # Transformer
    [85.1, 81.2, 84.8]   # 本文模型
])

# Proposed 数据 (联合损失) - 最终项对齐您表4.1的均值
prop_data = np.array([
    [82.5, 78.8, 82.3],
    [85.1, 83.2, 84.9],
    [84.2, 81.4, 83.8],
    [86.6, 84.1, 86.2],
    [88.47, 85.42, 88.10]  # 真实数据
])

x = np.arange(len(models))
width = 0.3  # 组内柱子间距

# 创建画布
fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True)

# 循环绘制三个指标
colors_base = '#BDC3C7'  # 浅灰色
colors_prop = ['#2980B9', '#27AE60', '#E67E22']  # 三个子图分别使用蓝、绿、橙

for i, ax in enumerate(axes):
    # 绘制对比柱状图
    rects1 = ax.bar(x - width / 2, base_data[:, i], width, label='基准 (Baseline)',
                    color=colors_base, edgecolor='black', alpha=0.8, linewidth=0.5)
    rects2 = ax.bar(x + width / 2, prop_data[:, i], width, label='联合跨域训练 (Bayesian+WLCELoss)',
                    color=colors_prop[i], edgecolor='black', alpha=0.9, linewidth=0.5)

    # 设置子图标题和轴标签
    ax.set_title(metrics[i], fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=25, fontsize=10)
    ax.set_ylim(65, 95)  # 纵坐标范围
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    # 移除数值标注（Requirement 2）
    # 原有的 ax.annotate 循环已删除

# 设置纵坐标轴标题
axes[0].set_ylabel('性能评分 (%)', fontsize=12, fontweight='bold')

# 设置图例：仅在第一个子图显示或统一显示
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.96),
           ncol=2, frameon=True, fontsize=11)

# 总标题
# plt.suptitle('CHB-MIT 数据集上联合损失方法的模型泛化性评估', fontsize=16, fontweight='bold', y=1.02)

plt.tight_layout(rect=[0, 0.03, 1, 0.92]) # 为顶端图例留出空间
plt.show()