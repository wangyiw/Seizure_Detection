import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 1. 准备数据
# 患者 ID (对应 X 轴)
patients = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '17', '18', '19', '20', '21', '22', '23', '24']

# --- 基线结果 (第一张表的数据) ---
base_acc = [98.81, 97.85, 91.63, 92.56, 99.54, 92.67, 97.25, 93.39, 84.58, 98.75, 94.63, 78.38, 94, 68.75, 84.37, 91.8, 90.33, 95.56, 79.5, 95.28, 94.87, 92.25, 88.79]
base_sens = [99.05, 99.39, 83.25, 89.66, 99.45, 91, 95, 89.22, 97.5, 97.75, 99, 82.4, 95.34, 60, 86.38, 95.6, 83.33, 91.11, 79.48, 100, 97.95, 86.5, 79.95]
base_spec = [98.57, 96.32, 100, 98.4, 99.63, 94.3, 99.5, 97.56, 71.67, 99.75, 90.25, 92.85, 97.34, 77.5, 82.36, 88, 97.33, 100, 96.1, 90.56, 91.79, 98, 95.63]
base_f1 = [98.82, 97.89, 90.86, 93.3, 99.54, 92.43, 97.19, 93.1, 86.35, 98.74, 94.85, 78.7, 93.62, 65.75, 84.32, 92.1, 89.61, 95.35, 78.4, 95.46, 95.02, 91.78, 87.58]
base_gmean = [98.81, 97.84, 91.24, 93.58, 99.54, 92.63, 97.22, 93.3, 83.59, 98.74, 94.52, 79.2, 93.87, 68.19, 84.34, 91.72, 90.06, 95.45, 87.38, 95.16, 94.82, 92.07, 88.35]

# --- 通道选择后结果 (第二张表的数据) ---
prop_acc = [99.41, 98.92, 99.61, 99.25, 99.45, 97.96, 99.84, 98.75, 99.58, 100, 97.05, 98, 94, 68.75, 84.37, 97.19, 99.67, 95.56, 97.97, 99.73, 99.23, 100, 91.95]
prop_sens = [99.76, 99.5, 100, 100, 99.63, 96.7, 100, 98.78, 99.17, 100, 99.62, 98.03, 95.34, 60, 86.38, 100, 100, 91.11, 99.5, 100, 100, 100, 98.42]
prop_spec = [99.2, 98.4, 99.25, 98.6, 99.3, 98.8, 99.7, 98.72, 99.85, 100, 95.5, 97.85, 97.34, 77.5, 82.36, 95.2, 99.4, 100, 96.8, 99.5, 98.6, 100, 97.5]
prop_f1 = [99.48, 98.95, 99.62, 99.29, 99.46, 97.74, 99.85, 98.75, 99.51, 100, 97.51, 97.03, 93.62, 65.75, 84.32, 97.54, 99.7, 95.35, 98.13, 99.75, 99.29, 100, 92.64]
prop_gmean = [99.48, 98.95, 99.62, 99.3, 99.46, 97.74, 99.85, 98.75, 99.51, 100, 97.53, 98, 93.87, 68.19, 84.34, 97.57, 99.7, 95.45, 98.14, 99.75, 99.3, 100, 92.8]

# 2. 绘图配置
metrics = [
    ("准确率", base_acc, prop_acc),
    ("敏感性", base_sens, prop_sens),
    ("特异性", base_spec, prop_spec),
    ("F1分数", base_f1, prop_f1),
    ("几何平均数", base_gmean, prop_gmean)
]

fig = plt.figure(figsize=(14, 10))

# 添加整体图表标题
fig.suptitle('不同患者性能指标对比', fontsize=15, fontweight='bold', y=0.995)

# 遍历 5 个指标画图
for i, (title, base_data, prop_data) in enumerate(metrics, 1):
    # 如果是最后一个指标，单独放在最后一行中央（或者像你图里那样排列）
    if i == 5:
        ax = plt.subplot(3, 2, (5, 6)) # 跨两列
    else:
        ax = plt.subplot(3, 2, i)
    
    # 绘制折线
    # 通道选择方法 (蓝色, 菱形)
    ax.plot(patients, prop_data, label='通道选择方法', marker='D', color='#3498db', linewidth=1.5, markersize=5)
    # 基线方法 (橙色, 正方形)
    ax.plot(patients, base_data, label='基线方法', marker='s', color='#e67e22', linewidth=1.5, markersize=5)
    
    # 图表细节设置
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('患者编号', fontsize=11)
    ax.set_ylabel(f'{title} (%)', fontsize=11)
    ax.set_ylim(0, 105) # 根据数据范围调整，示例图中有些从0开始，有些从40开始
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.tick_params(axis='both', which='major', labelsize=8)

# 添加全局图例
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc='lower right', bbox_to_anchor=(0.9, 0.1), fontsize=11)

plt.tight_layout(pad=3.0)

# 保存图片
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
images_dir = os.path.join(project_root, 'images')
os.makedirs(images_dir, exist_ok=True)
output_path = os.path.join(images_dir, 'single_line_charts.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"图片已保存到: {output_path}")