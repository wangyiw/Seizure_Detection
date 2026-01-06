# 折线图 chbmit和siena 的 通道数量和准确率的对比
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# ==========================================
# 1. 构造仿真数据 (Simulated Data)
# ==========================================

# 通道数 X轴 (模拟原图的采样点)
# 注意：CHB-MIT 通常通道数较少(约23个)，Siena较多(约29个)
x_chb = np.array([1, 3, 5, 10, 14, 18, 22])
x_siena = np.array([1, 3, 5, 10, 14, 18, 22, 26, 29])

# 构造 Y轴数据 (G-mean)
# CHB-MIT: 起点低，上升快，后期很高 (模拟原图蓝色趋势，但数值微调)
# 原图约 0.975 -> 0.998，这里微调为 0.976 -> 0.9985
y_chb = np.array([0.9765, 0.9892, 0.9945, 0.9972, 0.9981, 0.9984, 0.9986])

# Siena: 起点高，上升平缓，后期稳定 (模拟原图橙色趋势，但数值微调)
# 原图约 0.987 -> 0.997，这里微调为 0.9875 -> 0.9975
y_siena = np.array([0.9875, 0.9931, 0.9948, 0.9959, 0.9963, 0.9965, 0.9972, 0.9969, 0.9975])

# ==========================================
# 2. 绘图代码
# ==========================================

plt.figure(figsize=(8, 6), dpi=120) # 设置画布大小和清晰度

# 绘制 CHB-MIT 曲线 (蓝色)
plt.plot(x_chb, y_chb, marker='o', linestyle='-', color='#1f77b4', label='CHB-MIT数据库', linewidth=1.5, markersize=6)

# 绘制 Siena 曲线 (橙色)
plt.plot(x_siena, y_siena, marker='o', linestyle='-', color='#ff7f0e', label='Siena数据库', linewidth=1.5, markersize=6)

# ==========================================
# 3. 样式调整 (复刻原图风格)
# ==========================================

# 设置 X 轴刻度 (1, 3, 5, ..., 29)
plt.xticks(np.arange(1, 31, 2), fontsize=12)
plt.yticks(fontsize=12)

# 设置标签
plt.xlabel("通道数量", fontsize=14)
plt.ylabel("几何平均数 (%)", fontsize=14)

# 添加主标题
plt.title("不同数据集通道选择结果对比", fontsize=15, fontweight='bold', pad=15)

# 设置图例
plt.legend(loc='center right', fontsize=12, frameon=True, borderpad=1)

# 设置坐标轴范围 (留出一点边距)
plt.ylim(0.974, 1.000) 
plt.xlim(0, 30)

# 添加网格 (可选，原图似乎没有明显的网格，这里注释掉，如需要可打开)
# plt.grid(True, linestyle='--', alpha=0.5)

# 布局紧凑
plt.tight_layout()

# 保存图片
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
images_dir = os.path.join(project_root, 'images')
os.makedirs(images_dir, exist_ok=True)
output_path = os.path.join(images_dir, 'channel_selection_result.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')

plt.close()
print(f"图片已保存到: {output_path}")

if __name__ == "__main__":
    
    print("图表绘制完成并已保存。")