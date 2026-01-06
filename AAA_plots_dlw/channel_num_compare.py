import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 1. 准备数据
n_channels = [1, 2, 4, 6, 12, 18, 22]
g_mean = [82.26, 90.13, 95.80, 97.45, 96.30, 95.19, 94.79]
sensitivity = [76.20, 88.50, 96.10, 97.20, 96.80, 96.50, 96.40]

# 2. 开始绘图
plt.figure(figsize=(8, 5), dpi=100)
plt.plot(n_channels, g_mean, marker='o', label='几何平均数', linewidth=2, markersize=8)
plt.plot(n_channels, sensitivity, marker='s', label='敏感性', linestyle='--', alpha=0.8)

# 3. 标注最优值
plt.annotate(f'最优值 (6通道, {max(g_mean)}%)',
             xy=(6, 97.45), xytext=(8, 92),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=8),
             fontsize=10)

# 4. 图表细节
plt.xlabel('选择的通道数量', fontsize=12)
plt.ylabel('性能 (%)', fontsize=12)
plt.title('通道数量与性能关系', fontsize=13, fontweight='bold')
plt.xticks(np.arange(0, 24, 2))
plt.ylim(70, 100)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='lower right')
# 在原有代码基础上增加
plt.scatter([4.5], [97.45], color='red', marker='*', s=200, label='所提方法 (自适应N)', zorder=5)
# 4.5 是平均通道数，97.45 是平均 G-mean
# 5. 保存并展示
plt.tight_layout()

# 保存图片
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
images_dir = os.path.join(project_root, 'images')
os.makedirs(images_dir, exist_ok=True)
output_path = os.path.join(images_dir, 'channel_num_compare.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"图片已保存到: {output_path}")