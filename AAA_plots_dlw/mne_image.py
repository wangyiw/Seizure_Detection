import numpy as np
import mne
import matplotlib.pyplot as plt
import ast
import re
from matplotlib import cm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# ==========================================
# 1. 核心配置：贴合研究点
# ==========================================
N_COLS = 6
CMAP = "jet"
STANDARD_1020_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz", "FT9", "FT10"
]

CH_NAME_MAPPING = {
    "FP1": "Fp1", "FP2": "Fp2", "FZ": "Fz", "CZ": "Cz", "PZ": "Pz",
    "T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"
}

# ==========================================
# 2. 数据准备 (包含所有 chb 案例)
# ==========================================
data_from_table = {
    "chb01": "['FP2-F4']", "chb02": "['P7-T7']", "chb03": "['F3-C3']",
    "chb04": "['FP2-F8']", "chb05": "['P7-O1']", "chb06": "['T7-FT9']",
    "chb07": "['P3-O1']", "chb08": "['F8-T8']", "chb09": "['F7-T7']",
    "chb10": "['F7-T7']", "chb11": "['FP1-F3']",  "chb14": "['FZ-CZ']",
    "chb17": "['FZ-CZ']", "chb18": "['CZ-PZ']",
    "chb20": "['P4-O2']", "chb21": "['P7-T7']", "chb22": "['FT9-FT10']",
    "chb23": "['P3-O1']", "chb24": "['F8-T8']",
}


def clean_ch_name(name):
    name = name.strip().upper()
    return CH_NAME_MAPPING.get(name, name.capitalize())


def parse_to_nodes(val):
    if 'Full' in str(val): return STANDARD_1020_CHANNELS
    try:
        pairs = ast.literal_eval(val)
    except:
        pairs = re.findall(r'[A-Z0-9]+-[A-Z0-9]+', str(val))
    nodes = []
    for p in pairs: nodes.extend([clean_ch_name(n) for n in p.split('-')])
    return nodes


def get_smoothed_weights(selected_nodes, info, is_full=False):
    """
    通过高斯核函数产生平滑的显著性分布。
    如果是 Full，则返回全脑低权重（体现无聚焦）。
    """
    n_chs = len(STANDARD_1020_CHANNELS)
    if is_full:
        # 全通道显示为 0.15 的权重，在 0-1 的 vlim 下会显示为淡蓝色，体现没有显著聚焦
        return np.ones(n_chs) * 0.15

    w = np.zeros(n_chs)
    locs = np.array([ch['loc'][:3] for ch in info['chs']])

    for node in selected_nodes:
        if node in STANDARD_1020_CHANNELS:
            idx = STANDARD_1020_CHANNELS.index(node)
            target_loc = locs[idx]
            dists = np.linalg.norm(locs - target_loc, axis=1)
            # sigma = 0.06 控制热点的聚焦程度，越小越聚焦
            w += np.exp(-(dists ** 2) / (2 * 0.06 ** 2))

    if np.max(w) > 0: w /= np.max(w)  # 选中的点最大值为 1.0 (深红)
    return w


# ==========================================
# 3. 绘图逻辑
# ==========================================
def plot_optimized_topomaps(patient_dict):
    p_ids = sorted(patient_dict.keys())
    n_rows = int(np.ceil(len(p_ids) / N_COLS))

    # 初始化蒙版和布局
    montage = mne.channels.make_standard_montage("standard_1005")
    info = mne.create_info(ch_names=STANDARD_1020_CHANNELS, sfreq=256, ch_types="eeg")
    info.set_montage(montage)

    # facecolor='white' 确保背景纯净，适合插入论文
    fig = plt.figure(figsize=(16, n_rows * 3.2), facecolor='white')

    for i, pid in enumerate(p_ids):
        ax = fig.add_subplot(n_rows, N_COLS, i + 1)

        # 数据解析与权重计算
        is_full = 'Full' in str(patient_dict[pid])
        nodes = parse_to_nodes(patient_dict[pid])
        w = get_smoothed_weights(nodes, info, is_full=is_full)

        # 核心地形图绘制
        im, _ = mne.viz.plot_topomap(
            w, info, axes=ax, show=False,
            cmap=CMAP,
            vlim=(0, 1),  # 统一色标：0为深蓝，1为深红
            contours=0,  # 硕士论文通常不画生硬的等高线，平滑过度更专业
            sensors=False,
            extrapolate='head',
            res=128,  # 提高渲染分辨率
            sphere=0.12  # 标准头型缩放
        )

        # 设置标题 (例如 P1)
        ax.set_title(f"P{i + 1}", fontsize=12, fontweight='bold', pad=8)

        # 解决 tight_layout 警告的关键：使用 inset_axes 并微调 borderpad
        # 侧边微型色条
        ax_ins = inset_axes(ax, width="5%", height="70%", loc='center right', borderpad=-1.2)
        cbar = plt.colorbar(im, cax=ax_ins)
        cbar.ax.tick_params(labelsize=6)
        cbar.outline.set_visible(False)

    # 替换 plt.tight_layout() 为手动边距调整，彻底消除警告
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05, wspace=0.4, hspace=0.4)

    # 打印结论性信息供调试
    print(">>> 绘图已完成。")
    print(">>> 研究点体现：选择通道的患者显示局部深红热点；全通道患者显示整体淡蓝色。")
    plt.show()


if __name__ == "__main__":
    plot_optimized_topomaps(data_from_table)