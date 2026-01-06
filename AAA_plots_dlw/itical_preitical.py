import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import font_manager

# 常见中文字体候选（按常见程度排）
candidates = [
    "SimHei", "Microsoft YaHei", "PingFang SC", "Heiti SC",
    "Noto Sans CJK SC", "WenQuanYi Micro Hei", "Source Han Sans CN",
    "Arial Unicode MS"
]

available = {f.name for f in font_manager.fontManager.ttflist}
for name in candidates:
    if name in available:
        matplotlib.rcParams["font.sans-serif"] = [name]
        break

matplotlib.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# =========================
# 1) 生成示意EEG（时域）
# =========================
fs = 256                      # 采样率 Hz
duration_s = 5                # 5秒示意
t = np.arange(0, duration_s, 1/fs)

rng = np.random.default_rng(42)

def band_sine(t, freq, amp):
    return amp * np.sin(2 * np.pi * freq * t)

# 间期：较稳定的背景节律 + 少量噪声
interictal = (
    band_sine(t, 10, 30)      # alpha
    + band_sine(t, 6, 15)     # theta
    + rng.normal(0, 8, size=t.shape)
)

# 发作期：幅值更大 + 多频段叠加 + 非平稳增强（包络）
envelope = 1 + 0.8 * np.sin(2 * np.pi * 0.5 * t)  # 0.5Hz 缓慢调制，模拟发作波群增强
ictal = envelope * (
    band_sine(t, 3, 60)       # delta/slow
    + band_sine(t, 7, 35)     # theta
    + band_sine(t, 18, 25)    # beta
    + rng.normal(0, 15, size=t.shape)
)

# =========================
# 2) 频带功率折线（示意）
#    你也可以把下面数值替换为你实验算出来的真实结果
# =========================
bands = ["δ(0.5-4)", "θ(4-8)", "α(8-12)", "β(13-30)", "γ(30-48)"]
x = np.arange(len(bands))

# 相对功率（0-1），示意：发作期低频功率更高，间期alpha相对更明显
interictal_power = np.array([0.18, 0.20, 0.30, 0.22, 0.10])
ictal_power      = np.array([0.40, 0.28, 0.12, 0.14, 0.06])

# =========================
# 3) 作图
# =========================
fig, axes = plt.subplots(2, 1, figsize=(11, 7))

# (a) 时域折线对比
axes[0].plot(t * 1000, interictal, label="Interictal (发作间期)")
axes[0].plot(t * 1000, ictal, label="Ictal (发作期)")
axes[0].legend(loc="upper right")

# axes[0].set_title("Core Difference in EEG Signals: Ictal vs Interictal (Time-domain)")
axes[0].set_xlabel("Time (ms)")
axes[0].set_ylabel("Amplitude (µV)")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

# (b) 频带相对功率折线对比
axes[1].plot(x, interictal_power, marker="o", label="Interictal (发作间期)")
axes[1].plot(x, ictal_power, marker="o", label="Ictal (发作期)")
axes[0].legend(loc="upper right")
# axes[1].set_title("Band Power Comparison (Relative Power)")
axes[1].set_xlabel("Frequency Band")
axes[1].set_ylabel("Relative Power")
axes[1].set_xticks(x)
axes[1].set_xticklabels(bands)
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.savefig("Fig_seizure_vs_interictal.png", dpi=300)
plt.show()
