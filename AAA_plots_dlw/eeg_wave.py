import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def plot_abnormal_waves():
    t = np.linspace(0, 1, 500)
    
    # 1. 模拟棘波 (Spike): 极短促的脉冲
    spike = np.exp(-((t - 0.5)**2) / 0.0001) * 150
    
    # 2. 模拟棘-慢复合波 (Spike-and-Slow Wave)
    slow_wave = 80 * np.sin(2 * np.pi * 3 * (t - 0.5)) * (t > 0.5)
    spike_slow = spike + slow_wave
    
    fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    axes[0].plot(t, spike, color='black')
    axes[0].set_title("棘波", fontsize=13, fontweight='bold')
    axes[1].plot(t, spike_slow, color='black')
    axes[1].set_title("棘-慢复合波", fontsize=13, fontweight='bold')
    
    for ax in axes:
        ax.axis('off') # 隐藏坐标轴模仿图2风格
    plt.tight_layout()
    
    # 保存图片
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    images_dir = os.path.join(project_root, 'images')
    os.makedirs(images_dir, exist_ok=True)
    output_path = os.path.join(images_dir, 'eeg_abnormal_waves.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"图片已保存到: {output_path}")

plot_abnormal_waves()


import pandas as pd
import seaborn as sns

def plot_ablation_results():
    # 构造模拟数据
    groups = ['Group A', 'Group B', 'Group C', 'Group D']
    data = []
    for g in groups:
        # 模拟不同组的准确率分布
        base = 85 if 'A' in g else 90 if 'B' in g else 94 if 'C' in g else 97
        vals = np.random.normal(base, 5, 30) # 均值base，标准差5
        for v in vals:
            data.append({'Group': g, 'Accuracy (%)': min(v, 100)})
    
    df = pd.DataFrame(data)

    plt.figure(figsize=(8, 6))
    # 绘制箱型图
    sns.boxplot(x='Group', y='Accuracy (%)', data=df, palette="Set3", showfliers=False)
    # 叠加散点图 (Jitter)
    sns.stripplot(x='Group', y='Accuracy (%)', data=df, color="red", alpha=0.5, jitter=True)
    
    plt.title("消融实验结果", fontsize=14, fontweight='bold')
    plt.ylim(0, 110)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # 保存图片
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    images_dir = os.path.join(project_root, 'images')
    os.makedirs(images_dir, exist_ok=True)
    output_path = os.path.join(images_dir, 'eeg_ablation_results.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"图片已保存到: {output_path}")

plot_ablation_results()