import os
import numpy as np
import mne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 你自己的路径
EDF_PATH = r"E:\Data\chbmit\CHB-MIT\chb15\chb15_54.edf"
OUT_DIR = r"D:\Code\pycode\DTNet-master\AAA_plots_dlw\images"
os.makedirs(OUT_DIR, exist_ok=True)

# chb15_54 的发作区间（秒）
SEIZURES = [
    (263, 318),
    (843, 1020),
    (1524, 1595),
    (2179, 2250),
    (3428, 3460),
]

def stacked_plot_waveform_only(
    times, data_uV, ch_names,
    seizure_span=None,
    save_path="waveform.png",
    dpi=300,
    show_channel_names=True,   # True: 保留通道名；False: 通道名也不要
):
    """
    论文“纯波形”风格：
    - 不显示 x/y 坐标刻度、轴标题、边框
    - 只显示堆叠波形
    - 可选红色标注 seizure 区间
    """
    n_ch, _ = data_uV.shape

    # 自动设置通道间距（稳健）
    robust = np.median(np.abs(data_uV), axis=1) + 1e-6
    offset = 7.0 * np.median(robust)

    fig_h = max(6.0, 0.18 * n_ch + 1.2)
    fig, ax = plt.subplots(figsize=(16, fig_h), dpi=dpi)

    # 画堆叠波形
    for i in range(n_ch):
        ax.plot(times, data_uV[i] + (n_ch - 1 - i) * offset, linewidth=0.5)

    # 标注发作区间
    if seizure_span is not None:
        a, b = seizure_span
        ax.axvspan(a, b, color="red", alpha=0.16)

    # ======= 关键：去掉坐标/轴框（你要的） =======
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")
    for spine in ax.spines.values():
        spine.set_visible(False)

    # 可选：保留通道名（不算“坐标”，但更像脑电图）
    if show_channel_names:
        yticks = [(n_ch - 1 - i) * offset for i in range(n_ch)]
        ax.set_yticks(yticks)
        ax.set_yticklabels(ch_names, fontsize=8)
        # 但仍然不显示y轴刻度线
        ax.tick_params(axis="y", length=0)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Saved:", save_path)


def main():
    raw = mne.io.read_raw_edf(EDF_PATH, preload=False, verbose="ERROR")

    # ✅ 全通道：直接使用 EDF 内全部通道（如你还想过滤非EEG，可 pick_types(eeg=True)）
    # raw.pick_types(eeg=True)

    # 找出该文件“最长”的发作段
    seizure_span = max(SEIZURES, key=lambda x: x[1] - x[0])  # (843,1020) 是最长
    a, b = seizure_span
    print("Longest seizure in this EDF:", seizure_span, "duration(s)=", b-a)

    # 建议论文展示：只画“发作前后”一小段（更突出波形）
    pad_sec = 60  # 前后各 60 秒，你也可以改 30/120
    tmin = max(0, a - pad_sec)
    tmax = b + pad_sec

    seg = raw.copy().crop(tmin=tmin, tmax=tmax).load_data()
    data_uV = seg.get_data() * 1e6
    times = seg.times + tmin  # 绝对秒

    # 输出：纯波形图（不显示坐标）
    out_png = os.path.join(OUT_DIR, "chb15_54_longest_seizure_allch_waveform_only.png")
    out_pdf = os.path.join(OUT_DIR, "chb15_54_longest_seizure_allch_waveform_only.pdf")

    stacked_plot_waveform_only(
        times=times,
        data_uV=data_uV,
        ch_names=seg.ch_names,
        seizure_span=seizure_span,
        save_path=out_png,
        dpi=300,
        show_channel_names=True   # 若你想更“纯”，改 False
    )

    # 同时保存 PDF（论文更推荐）
    stacked_plot_waveform_only(
        times=times,
        data_uV=data_uV,
        ch_names=seg.ch_names,
        seizure_span=seizure_span,
        save_path=out_pdf,
        dpi=300,
        show_channel_names=True
    )

if __name__ == "__main__":
    main()
