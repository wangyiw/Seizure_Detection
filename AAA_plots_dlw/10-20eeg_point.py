import mne
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, PathPatch
from matplotlib.path import Path

# =========================
# ✅ 可调参数（都放这里）
# =========================
# --- 字体/显示 ---
FONT_SANS = ['SimHei']          # 中文字体
SHOW_MINUS = False              # 负号显示

# --- 画布与头部 ---
FIG_SIZE = (10, 10)
HEAD_RADIUS = 1.0
HEAD_LINEWIDTH = 2.5
NOSE_LINEWIDTH = 2.0

# --- 电极外观 ---
ELECTRODE_R = 0.10              # 电极圆半径（越大越显眼）
INNER_MARGIN = 0.06             # 电极圆到头圈的留白（越大越“更在内”）
LABEL_FONTSIZE = 11
ELECTRODE_LINEWIDTH = 1.6

# --- 电极分布/缩放 ---
GLOBAL_SCALE = 0.94             # 全局缩放（越大越靠近边界）
FRONTAL_PULL_ENABLE = True
FRONTAL_Y_THRESHOLD = 0.35
FRONTAL_PULL = 1.02             # 额区上拉倍数（小幅即可）

# --- C3/C4 单独微调（内收） ---
C3C4_X_INSET = 0.88             # <1 向中线内收；推荐 0.82~0.92

# --- ✅ 防贴合/防重叠：碰撞消解参数（关键） ---
MIN_ELECTRODE_GAP = 0.02        # 圆与圆之间的最小“空隙”（推荐 0.01~0.04）
COLLISION_ITERS = 120           # 迭代次数（越大越稳定，但更慢）
COLLISION_STEP = 0.55           # 每次迭代移动步长（0.3~0.8）
ANCHOR_STRENGTH = 0.05          # 拉回原始位置强度（0.02~0.10）

# --- 连线样式（无百分数标注） ---
LINK_COLOR = 'blue'
LINK_ALPHA = 0.4
LINK_LINEWIDTH = 1.1

# --- 参考线 ---
DRAW_REF_LINES = True
SAGITTAL_COLOR = 'red'
CORONAL_COLOR = 'green'
REF_LINESTYLE = '--'
REF_LINEWIDTH = 1.2
REF_LABEL_FONTSIZE = 13

# --- 输出 ---
SAVE_PDF = True
OUT_PDF_NAME = "eeg_montage_complete.pdf"

# --- 其他：哪些点固定不动（避免漂移） ---
FIXED_POINTS = {'Nz', 'Iz', 'Cz', 'Fpz', 'Pz', 'Oz'}  # 可按需删改
# A1/A2 默认放头圈外（不参与碰撞消解）
EAR_POINTS_OUTSIDE = True

# =========================
# Matplotlib 基础设置
# =========================
plt.rcParams['font.sans-serif'] = FONT_SANS
plt.rcParams['axes.unicode_minus'] = SHOW_MINUS


def cap_inside_head(p: np.ndarray, cap: float) -> np.ndarray:
    """把点限制在半径 cap 的圆内（保证电极圆完全在头圈内）"""
    r = np.linalg.norm(p)
    if r == 0:
        return p
    if r > cap:
        return p * (cap / r)
    return p


def draw_bezier_arc(ax, p1, p2, bend=0.15, color=LINK_COLOR, alpha=LINK_ALPHA, lw=LINK_LINEWIDTH):
    """绘制带弧度的连接线（无数字标注）"""
    mid = (p1 + p2) / 2
    direction = p2 - p1
    dist = np.linalg.norm(direction)
    if dist == 0:
        return

    normal = np.array([-direction[1], direction[0]], dtype=float)
    normal /= np.linalg.norm(normal)

    # 自动选择弯曲方向：让弧线远离圆心
    if np.dot(mid, normal) < 0:
        normal = -normal

    control = mid + normal * bend
    path_data = [
        (Path.MOVETO, p1),
        (Path.CURVE3, control),
        (Path.CURVE3, p2),
    ]
    codes, verts = zip(*path_data)
    patch = PathPatch(Path(verts, codes), facecolor='none',
                      edgecolor=color, linewidth=lw, alpha=alpha, zorder=3)
    ax.add_patch(patch)


def resolve_collisions(points: dict, cap_r: float, fixed: set, min_sep: float,
                       iters: int, step: float, anchor_strength: float,
                       ignore: set | None = None) -> dict:
    """
    简单力导向“碰撞消解”：
    - 任意两电极中心距离 < min_sep 就推开
    - 加一个轻微“锚定力”拉回原始位置，避免漂太远
    - 每步都 cap 到 cap_r 内
    """
    if ignore is None:
        ignore = set()

    names = [k for k in points.keys() if k not in ignore]
    P = {k: points[k].copy() for k in points}
    P0 = {k: points[k].copy() for k in points}  # 原始位置做锚定

    for _ in range(iters):
        disp = {k: np.zeros(2, dtype=float) for k in names}

        # 成对推开
        for i in range(len(names)):
            a = names[i]
            for j in range(i + 1, len(names)):
                b = names[j]

                pa, pb = P[a], P[b]
                d = pb - pa
                dist = np.linalg.norm(d)

                if dist < 1e-9:
                    # 完全重合时给一个随机方向
                    d = np.random.randn(2)
                    dist = np.linalg.norm(d)

                if dist < min_sep:
                    # 需要推开多少
                    push = (min_sep - dist) / dist * d
                    a_movable = a not in fixed
                    b_movable = b not in fixed

                    if a_movable and b_movable:
                        disp[a] -= 0.5 * push
                        disp[b] += 0.5 * push
                    elif a_movable and (not b_movable):
                        disp[a] -= push
                    elif (not a_movable) and b_movable:
                        disp[b] += push

        # 锚定：轻微拉回原位置（防止整体漂移）
        for k in names:
            if k in fixed:
                continue
            disp[k] += anchor_strength * (P0[k] - P[k])

        # 更新位置 + cap
        for k in names:
            if k in fixed:
                continue
            P[k] = P[k] + step * disp[k]
            P[k] = cap_inside_head(P[k], cap=cap_r)

    return P


def plot_complete_eeg_montage():
    # =========================
    # 1) 获取坐标
    # =========================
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
            points[custom_name] = pos_dict[mne_name][:2].copy()

    # =========================
    # 2) 归一化 + 分布调整
    # =========================
    y_norm = np.max([abs(points['Fpz'][1]), abs(points['Oz'][1])])
    x_norm = np.max([abs(points['T3'][0]), abs(points['T4'][0])])

    # cap_r：电极中心点最大半径（保证“圆”完全在头圈内）
    cap_r = HEAD_RADIUS - ELECTRODE_R - INNER_MARGIN

    for name in points:
        p = np.array([
            points[name][0] / x_norm * GLOBAL_SCALE,
            points[name][1] / y_norm * GLOBAL_SCALE
        ], dtype=float)

        # 额区轻微上拉
        if FRONTAL_PULL_ENABLE and p[1] > FRONTAL_Y_THRESHOLD:
            p[1] *= FRONTAL_PULL

        # C3/C4 内收（只收 X）
        if name in ('C3', 'C4'):
            p[0] *= C3C4_X_INSET

        # 先做一次 cap（初始就别太靠边）
        p = cap_inside_head(p, cap=cap_r)
        points[name] = p

    # 固定 Nz/Iz 到 cap_r（防止碰撞迭代把它们拉偏）
    points['Nz'] = np.array([0.0, cap_r])
    points['Iz'] = np.array([0.0, -cap_r])

    # A1/A2（耳电）放外面（不参与碰撞）
    ignore_for_collision = set()
    if EAR_POINTS_OUTSIDE and ('A1' in points and 'A2' in points):
        points['A1'] = np.array([-1.05, 0.0])
        points['A2'] = np.array([1.05, 0.0])
        ignore_for_collision.update({'A1', 'A2'})

    # =========================
    # ✅ 3) 碰撞消解：确保电极之间不贴合/不重叠
    # =========================
    min_sep = 2 * ELECTRODE_R + MIN_ELECTRODE_GAP
    points = resolve_collisions(
        points=points,
        cap_r=cap_r,
        fixed=set(FIXED_POINTS),
        min_sep=min_sep,
        iters=COLLISION_ITERS,
        step=COLLISION_STEP,
        anchor_strength=ANCHOR_STRENGTH,
        ignore=ignore_for_collision
    )

    # 再次强制 Nz/Iz（避免极少数情况下被数值扰动）
    points['Nz'] = np.array([0.0, cap_r])
    points['Iz'] = np.array([0.0, -cap_r])

    # =========================
    # 4) 开始绘图
    # =========================
    fig, ax = plt.subplots(figsize=FIG_SIZE, facecolor='white')
    ax.set_aspect('equal')

    # 头圈
    head_circle = Circle((0, 0), HEAD_RADIUS, color='black', fill=False,
                         linewidth=HEAD_LINEWIDTH, zorder=1)
    ax.add_patch(head_circle)

    # 鼻子
    nose = Polygon([(-0.08, HEAD_RADIUS), (0.08, HEAD_RADIUS), (0, HEAD_RADIUS + 0.12)],
                   color='black', fill=False, linewidth=NOSE_LINEWIDTH, zorder=2)
    ax.add_patch(nose)

    # 参考线
    if DRAW_REF_LINES:
        ax.plot([0, 0], [-1.35, 1.35], color=SAGITTAL_COLOR,
                linestyle=REF_LINESTYLE, linewidth=REF_LINEWIDTH, zorder=2)
        ax.text(0.02, 1.3, '矢状线', color=SAGITTAL_COLOR,
                fontsize=REF_LABEL_FONTSIZE, fontweight='bold')

        ax.plot([-1.35, 1.35], [0, 0], color=CORONAL_COLOR,
                linestyle=REF_LINESTYLE, linewidth=REF_LINEWIDTH, zorder=2)
        ax.text(1.25, -0.05, '冠状线', color=CORONAL_COLOR,
                fontsize=REF_LABEL_FONTSIZE, fontweight='bold')

    # =========================
    # 5) 连接线（无百分数标注）
    # =========================
    conn_list = [
        ('Nz', 'Fpz', 0.05), ('Fpz', 'Fz', 0.0), ('Fz', 'Cz', 0.0),
        ('Cz', 'Pz', 0.0), ('Pz', 'Oz', 0.0), ('Oz', 'Iz', 0.05),

        ('T3', 'C3', 0.08), ('C3', 'Cz', 0.08),
        ('Cz', 'C4', 0.08), ('C4', 'T4', 0.08),

        ('Fp1', 'F7', 0.15), ('F7', 'T3', 0.15),
        ('T3', 'T5', 0.15), ('T5', 'O1', 0.15),

        ('Fp2', 'F8', 0.15), ('F8', 'T4', 0.15),
        ('T4', 'T6', 0.15), ('T6', 'O2', 0.15),

        ('Fp1', 'F3', 0.12), ('F3', 'Fz', 0.12),
        ('Fz', 'F4', 0.12), ('F4', 'Fp2', 0.12),

        ('O1', 'P3', 0.12), ('P3', 'Pz', 0.12),
        ('Pz', 'P4', 0.12), ('P4', 'O2', 0.12),

        ('Fpz', 'Fp1', 0.05), ('Fpz', 'Fp2', 0.05),
        ('Oz', 'O1', 0.05), ('Oz', 'O2', 0.05),
    ]

    for a, b, bend in conn_list:
        if a in points and b in points:
            draw_bezier_arc(ax, points[a], points[b], bend=bend)

    # =========================
    # 6) 绘制电极点
    # =========================
    for name, p in points.items():
        x, y = float(p[0]), float(p[1])

        # A1/A2 已经在外侧就不再 cap
        if not (EAR_POINTS_OUTSIDE and name in ('A1', 'A2')):
            p2 = cap_inside_head(np.array([x, y]), cap=cap_r)
            x, y = float(p2[0]), float(p2[1])

        circ = Circle((x, y), ELECTRODE_R, facecolor='white', edgecolor='black',
                      linewidth=ELECTRODE_LINEWIDTH, zorder=5)
        ax.add_patch(circ)
        ax.text(x, y, name, ha='center', va='center',
                fontsize=LABEL_FONTSIZE, fontweight='bold', zorder=7)

    # =========================
    # 7) 输出
    # =========================
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.axis('off')

    if SAVE_PDF:
        plt.savefig(OUT_PDF_NAME, format='pdf', bbox_inches='tight')

    plt.show()


if __name__ == "__main__":
    plot_complete_eeg_montage()
