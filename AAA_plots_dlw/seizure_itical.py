import os
import numpy as np
import mne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================
# 发作间期
# =========================
EDF_PATH = r"E:\Data\chbmit\CHB-MIT\chb15\chb15_54.edf"   # 改成你的 EDF
OUT_DIR  = r"D:\Code\pycode\DTNet-master\AAA_plots_dlw\images"
os.makedirs(OUT_DIR, exist_ok=True)

# chb15_54 发作区间（秒）——你之前给过
SEIZURES = [
    (263, 318),
    (843, 1020),
    (1524, 1595),
    (2179, 2250),
    (3428, 3460),
]

# =========================
# 1) 工具函数：检查区间重叠
# =========================
def overlaps(a0, a1, b0, b1):
    return max(a0, b0) < min(a1, b1)

def find_interictal_segment(total_sec, seizures, seg_len, buffer_sec=300, prefer_before=True):
    """
    找一段长度=seg_len 的 interictal（发作间期）区间，避开所有 seizure 并加 buffer。
    buffer_sec=300 表示离任何发作至少 5 分钟。
    prefer_before=True: 优先在选中发作之前找（更常用）。
    """
    # 把 seizure 扩张 buffer
    blocked = []
    for s, e in seizures:
        blocked.append((max(0, s - buffer_sec), min(total_sec, e + buffer_sec)))

    # 扫描候选起点（步长可以调小/调大）
    step = 10  # seconds
    if prefer_before:
        # 从前往后找
        candidates = np.arange(0, total_sec - seg_len, step)
    else:
        # 从后往前找
        candidates = np.arange(total_sec - seg_len, 0, -step)

    for t0 in candidates:
        t1 = t0 + seg_len
        ok = True
        for b0, b1 in blocked:
            if overlaps(t0, t1, b0, b1):
                ok = False
                break
        if ok:
            return float(t0), float(t1)

    raise RuntimeError("找不到满足 buffer 的 interictal 区间，请减小 buffer_sec 或换 EDF 文件。")

# =========================
# 2) 主绘图：每通道一个小子图，叠加两条线
# =========================
def plot_ictal_vs_interictal_grid(
    raw, t_ictal, t_inter, out_png, out_pdf,
    n_cols=8,        # 每行多少个通道小图（你示例图很密，可以 8~10）
    resample_sfreq=128,   # 为了画图更快，建议降采样；保持形态足够
    bandpass=(0.5, 40.0), # 论文常用 EEG 可视化带通
    show_legend=False     # True: 每个小图都legend会很乱，建议False
):
    # 取全通道（如果你 EDF 里混了非EEG，可用 pick_types(eeg=True)）
    # raw = raw.copy().pick_types(eeg=True)

    sfreq = float(raw.info["sfreq"])
    total_sec = raw.times[-1]
    print(f"sfreq={sfreq}, duration={total_sec:.1f}s, n_ch={len(raw.ch_names)}")

    a, b = t_ictal
    c, d = t_inter
    seg_len = b - a
    assert abs((d - c) - seg_len) < 1e-6

    # 裁剪两段并做相同预处理（filter + resample）
    seg_ictal = raw.copy().crop(tmin=a, tmax=b).load_data()
    seg_inter = raw.copy().crop(tmin=c, tmax=d).load_data()

    # 滤波（可选，但论文展示通常更清晰）
    if bandpass is not None:
        l_freq, h_freq = bandpass
        seg_ictal.filter(l_freq=l_freq, h_freq=h_freq, verbose="ERROR")
        seg_inter.filter(l_freq=l_freq, h_freq=h_freq, verbose="ERROR")

    # 降采样
    if resample_sfreq is not None and resample_sfreq < sfreq:
        seg_ictal.resample(resample_sfreq, npad="auto")
        seg_inter.resample(resample_sfreq, npad="auto")

    x = seg_ictal.times  # 两段长度一致
    Y_ictal = seg_ictal.get_data() * 1e6  # µV
    Y_inter = seg_inter.get_data() * 1e6  # µV

    n_ch = Y_ictal.shape[0]
    n_rows = int(np.ceil(n_ch / n_cols))

    # —— 视觉风格：仿你给的拼图（深色背景 + 白色边框）
    fig = plt.figure(figsize=(2.1 * n_cols, 2.0 * n_rows), dpi=300)
    fig.patch.set_facecolor("black")

    axes = []
    for i in range(n_ch):
        ax = fig.add_subplot(n_rows, n_cols, i + 1)
        axes.append(ax)
        ax.set_facecolor("black")

        # 两段叠加：蓝=interictal，橙=ictal
        ax.plot(x, Y_inter[i], linewidth=1.0, label="Interictal")
        ax.plot(x, Y_ictal[i], linewidth=1.0, label="Ictal")

        # 通道名
        ax.set_title(raw.ch_names[i], fontsize=8, color="white", pad=2)

        # 去掉坐标刻度（更像拼图）
        ax.set_xticks([])
        ax.set_yticks([])

        # 白色边框
        for spine in ax.spines.values():
            spine.set_color("white")
            spine.set_linewidth(0.8)

        # 统一 y 轴范围（用两段合起来的 robust 范围，更易比较）
        yy = np.concatenate([Y_inter[i], Y_ictal[i]])
        med = np.median(yy)
        mad = np.median(np.abs(yy - med)) + 1e-6
        ylim = 6 * mad  # 可调：越大越“平”，越小越“放大”
        ax.set_ylim(med - ylim, med + ylim)

        if show_legend and i == 0:
            leg = ax.legend(fontsize=7, frameon=True)
            leg.get_frame().set_facecolor("black")
            leg.get_frame().set_edgecolor("white")
            for txt in leg.get_texts():
                txt.set_color("white")

    # 隐藏多余子图
    for j in range(n_ch, n_rows * n_cols):
        ax = fig.add_subplot(n_rows, n_cols, j + 1)
        ax.axis("off")

    # 输出
    plt.tight_layout(pad=0.6)
    plt.savefig(out_png, bbox_inches="tight", pad_inches=0.02)
    plt.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Saved:", out_png)
    print("Saved:", out_pdf)

# =========================
# 3) 运行：自动选最长发作段 + 找等长 interictal
# =========================
if __name__ == "__main__":
    raw = mne.io.read_raw_edf(EDF_PATH, preload=False, verbose="ERROR")

    total_sec = raw.times[-1]

    # 选 EDF 内“最长的发作段”
    ictal_span = max(SEIZURES, key=lambda x: x[1] - x[0])
    a, b = ictal_span
    seg_len = b - a
    print("Selected ictal:", ictal_span, "len=", seg_len)

    # 找等长 interictal（默认离任何发作至少 5 分钟）
    inter_span = find_interictal_segment(
        total_sec=total_sec,
        seizures=SEIZURES,
        seg_len=seg_len,
        buffer_sec=300,     # 你想更“干净”就加大，例如 600
        prefer_before=True
    )
    print("Selected interictal:", inter_span)

    out_png = os.path.join(OUT_DIR, "chb15_54_ictal_vs_interictal_allch_grid.png")
    out_pdf = os.path.join(OUT_DIR, "chb15_54_ictal_vs_interictal_allch_grid.pdf")

    plot_ictal_vs_interictal_grid(
        raw=raw,
        t_ictal=ictal_span,
        t_inter=inter_span,
        out_png=out_png,
        out_pdf=out_pdf,
        n_cols=8,              # 通道多就用 8~10
        resample_sfreq=128,    # 画图更快
        bandpass=(0.5, 40.0),  # 论文展示更清晰
        show_legend=False
    )
