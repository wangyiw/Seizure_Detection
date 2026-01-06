import os
import numpy as np
import mne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================
# 0) 路径：你只需要改这里
# =========================
EDF_PATH = r"E:\Data\chbmit\CHB-MIT\chb15\chb15_54.edf"   # <- 改成你的真实路径
OUT_DIR  = r"D:\CHBMIT\figs"                # <- 输出目录
os.makedirs(OUT_DIR, exist_ok=True)

# =========================
# 1) 患者15（channels changed）完整通道顺序（去掉 '-'，并去重保持顺序）
#    来源：你上传的通道说明（Channels changed 到 Channel 38）:contentReference[oaicite:4]{index=4}
# =========================
ordered_channels_raw = [
    "FP1-F7","F7-T7","T7-P7","P7-O1",
    "FP1-F3","F3-C3","C3-P3","P3-O1",
    "FZ-CZ","CZ-PZ","PZ-OZ",
    "FP2-F4","F4-C4","C4-P4","P4-O2",
    "FP2-F8","F8-T8","T8-P8","P8-O2",
    "P7-T7","T7-FT9","FT9-FT10","FT10-T8","T8-P8",
    "FC1-Ref","FC2-Ref","FC5-Ref","FC6-Ref",
    "CP1-Ref","CP2-Ref","CP5-Ref","CP6-Ref",
]
# 去重（保持顺序）
seen = set()
ordered_channels = []
for ch in ordered_channels_raw:
    if ch not in seen:
        ordered_channels.append(ch)
        seen.add(ch)

# =========================
# 2) chb15_54 的发作区间（秒）
#    来源：你上传的 seizure 时间表:contentReference[oaicite:5]{index=5}
# =========================
SEIZURES = [
    (263, 318),
    (843, 1020),
    (1524, 1595),
    (2179, 2250),
    (3428, 3460),
]

# =========================
# 3) 工具：分块读取 + 抽取降采样（避免一次性 load 全时长全通道）
# =========================
def build_overview_decimated(raw, tmin, tmax, out_sfreq=4.0, block_sec=60.0):
    """返回(overview_times_sec, overview_data_uV)，data shape=(n_ch, n_t)"""
    sfreq = float(raw.info["sfreq"])
    decim = int(round(sfreq / out_sfreq))
    decim = max(decim, 1)
    actual_out_sfreq = sfreq / decim

    start_samp = int(np.floor(tmin * sfreq))
    stop_samp  = int(np.floor(tmax * sfreq))
    block_samp = int(block_sec * sfreq)

    xs = []
    ys = []

    s = start_samp
    while s < stop_samp:
        e = min(s + block_samp, stop_samp)
        data = raw.get_data(start=s, stop=e)          # shape (n_ch, n_samp)
        data = data[:, ::decim] * 1e6                 # -> µV
        ys.append(data)

        # 这一块的时间轴（秒）
        n = data.shape[1]
        t0 = s / sfreq
        t = t0 + np.arange(n) / actual_out_sfreq
        xs.append(t)

        s = e

    x = np.concatenate(xs)
    y = np.concatenate(ys, axis=1)
    return x, y

def stacked_plot(times, data_uV, ch_names, spans, x_unit="s", save_path="out.png", dpi=300):
    """堆叠波形 + 标注多个区间 spans=[(start,end),...]，times单位与 spans一致"""
    n_ch, n_t = data_uV.shape

    # 用稳健幅值估计间距
    robust = np.median(np.abs(data_uV), axis=1) + 1e-6
    offset = 6.0 * np.median(robust)

    fig_h = max(6.0, 0.18 * n_ch + 2.0)  # 通道多时自动增高
    fig, ax = plt.subplots(figsize=(16, fig_h), dpi=dpi)

    for i in range(n_ch):
        ax.plot(times, data_uV[i] + (n_ch - 1 - i) * offset, linewidth=0.5)

    # 标注发作区间
    for (a, b) in spans:
        ax.axvspan(a, b, color="red", alpha=0.16)

    ax.set_yticks([(n_ch - 1 - i) * offset for i in range(n_ch)])
    ax.set_yticklabels(ch_names)
    ax.set_xlabel(f"Time ({x_unit})")
    ax.set_title("")  # 不要标题，论文更干净
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Saved:", save_path)

# =========================
# 4) 主流程：读取 EDF -> 全通道 -> 概览图 + 每段发作放大图
# =========================
def main():
    raw = mne.io.read_raw_edf(EDF_PATH, preload=False, verbose="ERROR")

    # 取 EDF 中实际存在的通道；优先用 ordered_channels 的顺序
    ch_in_file = raw.ch_names
    picked = [ch for ch in ordered_channels if ch in ch_in_file]
    if len(picked) == 0:
        # 万一命名不一致，至少保证“全通道”
        picked = ch_in_file

    raw = raw.copy().pick_channels(picked)

    sfreq = float(raw.info["sfreq"])
    total_sec = raw.times[-1]
    print(f"Loaded: {os.path.basename(EDF_PATH)} | channels={len(raw.ch_names)} | sfreq={sfreq} | dur={total_sec/3600:.2f}h")

    # -------- 4.1 概览图（全通道、降到 4Hz、横轴用分钟更直观）--------
    tmin, tmax = 0.0, total_sec
    ov_t, ov_y = build_overview_decimated(raw, tmin, tmax, out_sfreq=4.0, block_sec=60.0)

    # 把秒换成分钟显示
    ov_t_min = ov_t / 60.0
    spans_min = [(a/60.0, b/60.0) for (a, b) in SEIZURES]

    overview_png = os.path.join(OUT_DIR, "chb15_54_overview_allch_marked.png")
    overview_pdf = os.path.join(OUT_DIR, "chb15_54_overview_allch_marked.pdf")
    stacked_plot(ov_t_min, ov_y, raw.ch_names, spans_min, x_unit="min", save_path=overview_png, dpi=300)

    # 同样保存 PDF（论文更推荐 PDF/矢量）
    stacked_plot(ov_t_min, ov_y, raw.ch_names, spans_min, x_unit="min", save_path=overview_pdf, dpi=300)

    # -------- 4.2 每段发作放大图（全通道，发作前后各2分钟）--------
    pad = 120  # seconds
    for idx, (a, b) in enumerate(SEIZURES, 1):
        z0 = max(0.0, a - pad)
        z1 = min(total_sec, b + pad)

        seg = raw.copy().crop(tmin=z0, tmax=z1).load_data()
        data = seg.get_data() * 1e6
        t = seg.times + z0  # 绝对秒

        zoom_png = os.path.join(OUT_DIR, f"chb15_54_zoom_seiz{idx}_allch.png")
        zoom_pdf = os.path.join(OUT_DIR, f"chb15_54_zoom_seiz{idx}_allch.pdf")

        stacked_plot(t, data, seg.ch_names, [(a, b)], x_unit="s", save_path=zoom_png, dpi=300)
        stacked_plot(t, data, seg.ch_names, [(a, b)], x_unit="s", save_path=zoom_pdf, dpi=300)


if __name__ == "__main__":
    main()
