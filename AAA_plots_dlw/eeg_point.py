import mne
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, PathPatch
from matplotlib.path import Path
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# 1. 解决中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def draw_bezier_arc(ax, p1, p2, bend=0.15, color='blue', alpha=0.4):
    """绘制带弧度的蓝色连线"""
    mid = (p1 + p2) / 2
    direction = p2 - p1
    dist = np.linalg.norm(direction)
    if dist == 0: return mid

    # 计算法向量
    normal = np.array([-direction[1], direction[0]])
    normal = normal / np.linalg.norm(normal)

    # 自动判断弯曲方向：远离圆心
    if np.dot(mid, normal) < 0:
        normal = -normal

    control = mid + normal * bend

    path_data = [(Path.MOVETO, p1), (Path.CURVE3, control), (Path.CURVE3, p2)]
    codes, verts = zip(*path_data)
    path = Path(verts, codes)
    patch = PathPatch(path, facecolor='none', edgecolor=color, linewidth=1.1, alpha=alpha, zorder=3)
    ax.add_patch(patch)
    # 返回标注文字的位置（控制点稍微往回缩一点）
    return mid + normal * (bend * 0.6)


def plot_complete_eeg_montage():
    # 2. 坐标获取与映射
    montage = mne.channels.make_standard_montage('standard_1005')
    pos_dict = montage.get_positions()['ch_pos']

    target_map = {
        'Nz': 'Nz', 'Fpz': 'Fpz', 'Fp1': 'Fp1', 'Fp2': 'Fp2',
        'F7': 'F7', 'F3': 'F3', 'Fz': 'Fz', 'F4': 'F4', 'F8': 'F8',
        'T3': 'T7', 'C3': 'C3', 'Cz': 'Cz', 'C4': 'C4', 'T4': 'T8',
        'A1': 'LPA', 'A2': 'RPA', 'T5': 'P7', 'P3': 'P3', 'Pz': 'Pz',
        'P4': 'P4', 'T6': 'P8', 'O1': 'O1', 'Oz': 'Oz', 'O2': 'O2', 'Iz': 'Iz'
    }

    points = {}
    for custom_name, mne_name in target_map.items():
        if mne_name in pos_dict:
            points[custom_name] = pos_dict[mne_name][:2]

    # 坐标归一化
    y_norm = np.max([abs(points['Fpz'][1]), abs(points['Oz'][1])])
    x_norm = np.max([abs(points['T3'][0]), abs(points['T4'][0])])
    for name in points:
        points[name] = np.array([points[name][0] / x_norm * 0.88, points[name][1] / y_norm * 0.88])

    # 3. 绘图设置
    fig, ax = plt.subplots(figsize=(10, 10), facecolor='white')
    ax.set_aspect('equal')

    # 绘制头圆
    head_circle = Circle((0, 0), 1.0, color='black', fill=False, linewidth=2.5, zorder=1)
    ax.add_patch(head_circle)

    # 绘制鼻子
    nose = Polygon([(-0.08, 1.0), (0.08, 1.0), (0, 1.12)], color='black', fill=False, linewidth=2)
    ax.add_patch(nose)

    # 参考线
    ax.plot([0, 0], [-1.35, 1.35], color='red', linestyle='--', linewidth=1.2, zorder=2)
    ax.text(0.02, 1.3, '矢状线', color='red', fontsize=13, fontweight='bold')
    ax.plot([-1.35, 1.35], [0, 0], color='green', linestyle='--', linewidth=1.2, zorder=2)
    ax.text(1.25, -0.05, '冠状线', color='green', fontsize=13, fontweight='bold')

    # 4. 补全所有连接线 (Connections)
    # 格式: (点1, 点2, 标注文字, 弯曲程度)
    conn_list = [
        # --- 垂直中轴线 ---
        ('Nz', 'Fpz', '10%', 0.05), ('Fpz', 'Fz', '20%', 0), ('Fz', 'Cz', '20%', 0),
        ('Cz', 'Pz', '20%', 0), ('Pz', 'Oz', '20%', 0), ('Oz', 'Iz', '10%', 0.05),

        # --- 水平中轴线 ---
        ('T3', 'C3', '20%', 0.08), ('C3', 'Cz', '20%', 0.08),
        ('Cz', 'C4', '20%', 0.08), ('C4', 'T4', '20%', 0.08),

        # --- 左侧外环线 ---
        ('Fp1', 'F7', '10%', 0.15), ('F7', 'T3', '10%', 0.15),
        ('T3', 'T5', '10%', 0.15), ('T5', 'O1', '10%', 0.15),

        # --- 右侧外环线 (补全) ---
        ('Fp2', 'F8', '10%', 0.15), ('F8', 'T4', '10%', 0.15),
        ('T4', 'T6', '10%', 0.15), ('T6', 'O2', '10%', 0.15),

        # --- 前部内横线 (补全) ---
        ('Fp1', 'F3', '25%', 0.12), ('F3', 'Fz', '25%', 0.12),
        ('Fz', 'F4', '25%', 0.12), ('F4', 'Fp2', '25%', 0.12),

        # --- 后部内横线 (补全) ---
        ('O1', 'P3', '25%', 0.12), ('P3', 'Pz', '25%', 0.12),
        ('Pz', 'P4', '25%', 0.12), ('P4', 'O2', '25%', 0.12),

        # --- 额叶与耳部特殊弧线 ---
        ('Fpz', 'Fp1', '5%', 0.05), ('Fpz', 'Fp2', '5%', 0.05),
        ('Oz', 'O1', '5%', 0.05), ('Oz', 'O2', '5%', 0.05),
    ]

    for p1_n, p2_n, txt, bnd in conn_list:
        if p1_n in points and p2_n in points:
            # 自动调整左右对称的弯曲方向
            is_right_side = points[p1_n][0] > 0.1 and points[p2_n][0] > 0.1
            actual_bend = bnd if not is_right_side else bnd  # 逻辑在函数内部已处理

            txt_pos = draw_bezier_arc(ax, points[p1_n], points[p2_n], bend=actual_bend)
            ax.text(txt_pos[0], txt_pos[1], txt, color='blue', fontsize=8,
                    style='italic', ha='center', va='center', zorder=6)

    # 5. 绘制电极点
    for name, (x, y) in points.items():
        # 手动修正
        if name == 'Nz': y = 1.0
        if name == 'Iz': y = -1.0
        if name in ['A1', 'A2']:
            x, y = ((-1.05, 0) if name == 'A1' else (1.05, 0))

        # 白色背景圆圈
        circ = Circle((x, y), 0.08, facecolor='white', edgecolor='black', linewidth=1.5, zorder=5)
        ax.add_patch(circ)
        ax.text(x, y, name, ha='center', va='center', fontsize=10, fontweight='bold', zorder=7)

    # 6. 整理与输出
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.axis('off')

    # plt.title("EEG 10-20 系统电极定位原理图 (完整对称版)", fontsize=16, pad=20)
    plt.savefig("eeg_montage_complete.pdf", format='pdf', bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    plot_complete_eeg_montage()