import os
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 设置绘图风格
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']  # 显示中文
plt.rcParams['axes.unicode_minus'] = False

def generate_mock_data(mean_val, std=2.0, n=23):
    """根据均值生成模拟分布数据（实际使用时请替换为你的患者原始数据）"""
    return np.random.normal(mean_val, std, n)

# ==========================================
# 1. 准备模型消融实验数据 (Module Ablation)
# ==========================================
modules = ['CWSTI', 'SKAttenton1d\nFusion', 'Decision Fusion', 'DWTCN', 'None\n(Proposed)']
# 你提供的平均 Acc/%
mod_acc_means = [85.06, 85.21, 86.28, 84.71, 88.47]

mod_data = []
for name, m_acc in zip(modules, mod_acc_means):
    # 生成 23 个模拟点
    values = generate_mock_data(m_acc)
    for v in values:
        mod_data.append({'Module': name, 'Accuracy (%)': v})
df_mod = pd.DataFrame(mod_data)

# ==========================================
# 2. 准备损失函数消融实验数据 (Loss Ablation)
# ==========================================
losses = ['CELoss', 'WLCELoss', 'BayesianIRM\n+CELoss', 'BayesianIRM\n+WLCELoss']
# 你提供的平均 Acc/%
loss_acc_means = [84.44, 85.37, 86.59, 88.47]

loss_data = []
for name, l_acc in zip(losses, loss_acc_means):
    values = generate_mock_data(l_acc)
    for v in values:
        loss_data.append({'Loss Function': name, 'Accuracy (%)': v})
df_loss = pd.DataFrame(loss_data)

# ==========================================
# 3. 绘图
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# 图 A: 模块消融
sns.boxplot(x='Module', y='Accuracy (%)', data=df_mod, ax=ax1, palette="Set3", showfliers=False)
sns.stripplot(x='Module', y='Accuracy (%)', data=df_mod, ax=ax1, color="red", alpha=0.4, jitter=True, size=4)
ax1.set_title("图 A: 网络模块消融实验 (准确率)", fontsize=14, fontweight='bold')
ax1.set_ylim(70, 100)

# 图 B: 损失函数消融
sns.boxplot(x='Loss Function', y='Accuracy (%)', data=df_loss, ax=ax2, palette="Pastel1", showfliers=False)
sns.stripplot(x='Loss Function', y='Accuracy (%)', data=df_loss, ax=ax2, color="red", alpha=0.4, jitter=True, size=4)
ax2.set_title("图 B: 损失函数消融实验 (准确率)", fontsize=14, fontweight='bold')
ax2.set_ylim(70, 100)

plt.tight_layout()

# 保存图片
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
images_dir = os.path.join(project_root, 'images')
os.makedirs(images_dir, exist_ok=True)
output_path = os.path.join(images_dir, 'ablation_study.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"图片已保存到: {output_path}")