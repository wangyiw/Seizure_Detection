import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# =========================
# 1) 参数
# =========================
NPY_DIR = r"E:\Data\chbmit\CHB_all_user\chb01\Seizure"
OUT_DIR = r"E:\Data\chbmit\figs"
os.makedirs(OUT_DIR, exist_ok=True)

FS = 256
N_FILES = 3
LINEWIDTH = 0.8

# 单个固定窗口：2-4s
WIN_START = 2.0
WIN_END   = 4.0
RECT_FACE = (1.0, 0.0, 0.0, 0.15)
RECT_EDGE = (1.0, 0.0, 0.0, 0.95)
RECT_WIDTH_RATIO = 0.25   # 红框宽度占整图 1/4
RECT_START_RATIO = 0.25   # 红框从整图的 1/4 处开始（你也可以改成 0.0 / 0.1 / 0.5）

# 如果你希望所有图“统一显示固定时长”，把这个设为 True，并设置 TARGET_SECONDS
USE_FIXED_SECONDS = False
TARGET_SECONDS = 8.0


def load_npy_as_eeg(fp: str):
    x = np.load(fp, allow_pickle=False)
    x = np.asarray(x)

    if x.ndim == 1:
        x = x[None, :]
    elif x.ndim == 2:
        # 统一成 (n_ch, n_samples)
        if x.shape[0] <= 64 and x.shape[1] > x.shape[0]:
            pass
        elif x.shape[1] <= 64 and x.shape[0] > x.shape[1]:
            x = x.T
        else:
            x = x if x.shape[0] < x.shape[1] else x.T
    else:
        x = x.reshape(1, -1)

    return x.astype(np.float32)


def plot_full_eeg(ax, eeg, fs, draw_rect=False, lw=0.8):
    """
    画“完整波形铺满”的 EEG：
    - 默认 x 轴用真实时长，不会出现右侧空白
    - 也可选择固定显示 TARGET_SECONDS（但若数据不足仍会空白）
    """
    n_ch, n_samp = eeg.shape

    # 真实时长
    duration = n_samp / fs

    # 是否固定显示
    if USE_FIXED_SECONDS:
        show_seconds = min(TARGET_SECONDS, duration)  # 避免空白：最多显示到真实时长
    else:
        show_seconds = duration

    max_n = int(show_seconds * fs)
    eeg = eeg[:, :max_n]
    n_ch, n_samp = eeg.shape
    t = np.arange(n_samp) / fs

    # 堆叠间距
    med = np.median(eeg)
    mad = np.median(np.abs(eeg - med)) + 1e-6
    scale = 6 * mad
    offsets = np.arange(n_ch)[::-1] * scale

    # 全段波形
    for i in range(n_ch):
        ax.plot(t, eeg[i] + offsets[i], lw=lw)

    # 红框（只叠加，不裁剪波形）
    if draw_rect:
        # 框也要裁到图的时间范围内
        # ===== 红框按比例：占整图宽度的 1/4 =====
        rect_w = RECT_WIDTH_RATIO * show_seconds
        x0 = RECT_START_RATIO * show_seconds
        x1 = min(show_seconds, x0 + rect_w)

        if x1 > x0:
            y_min = (eeg.min() + offsets[-1])
            y_max = (eeg.max() + offsets[0])
            rect = Rectangle(
                (x0, y_min), x1 - x0, (y_max - y_min),
                facecolor=RECT_FACE,
                edgecolor=RECT_EDGE,
                linewidth=2.2
            )
            ax.add_patch(rect)

    # 关键：xlim 用 show_seconds（真实时长），不会出现空白
    ax.set_xlim(0, show_seconds)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(2.0)


def main():
    files = sorted(glob.glob(os.path.join(NPY_DIR, "*.npy")))
    if len(files) == 0:
        raise FileNotFoundError(f"目录下找不到 .npy：{NPY_DIR}")
    files = files[:N_FILES]

    fig = plt.figure(figsize=(6.0, 4.2), dpi=300)
    fig.patch.set_facecolor("white")

    # 三张叠放（底->中->顶）
    positions = [
        [0.08, 0.28, 0.84, 0.62],  # 顶层
        [0.04, 0.34, 0.84, 0.62],  # 中层
        [0.00, 0.40, 0.84, 0.62],  # 底层
    ]
    order = [2, 1, 0]

    for pos_idx in order:
        fp = files[pos_idx]
        eeg = load_npy_as_eeg(fp)
        ax = fig.add_axes(positions[pos_idx])

        # 只在顶层画红框
        plot_full_eeg(ax, eeg, FS, draw_rect=(pos_idx == 0), lw=LINEWIDTH)

    # fig.text(0.5, 0.03, "2-4s滑动窗口切片", ha="center", va="bottom", fontsize=12)

    out_png = os.path.join(OUT_DIR, "eeg_full_no_blank_with_2_4s_rect.png")
    out_pdf = os.path.join(OUT_DIR, "eeg_full_no_blank_with_2_4s_rect.pdf")
    plt.savefig(out_png, bbox_inches="tight", pad_inches=0.02)
    plt.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    print("Saved:", out_png)
    print("Saved:", out_pdf)


if __name__ == "__main__":
    main()
