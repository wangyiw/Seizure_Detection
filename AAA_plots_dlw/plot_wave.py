import numpy as np
import matplotlib.pyplot as plt

# =========================
# 1) 时间轴（ms）
# =========================
T_MS = 700
t = np.linspace(0, T_MS, T_MS + 1)

# =========================
# 2) 基本波形构造函数
# =========================
def gaussian_pulse(t, amp, mu, sigma):
    """高斯脉冲，用于模拟尖锐/尖波主峰"""
    return amp * np.exp(-0.5 * ((t - mu) / sigma) ** 2)

def slow_wave(t, amp, start, freq_hz, decay_ms):
    """
    慢波：从 start 开始的衰减正弦
    freq_hz: 频率（Hz），2-4 Hz 常用于慢波
    decay_ms: 衰减时间常数（ms）
    """
    y = np.zeros_like(t, dtype=float)
    idx = t >= start
    tt = (t[idx] - start) / 1000.0  # 秒
    y[idx] = amp * np.sin(2 * np.pi * freq_hz * tt) * np.exp(-(t[idx] - start) / decay_ms)
    return y

def add_baseline_noise(x, noise_uv=0.0, seed=0):
    """可选：加少量基线噪声（用于更像EEG），默认不加"""
    if noise_uv <= 0:
        return x
    rng = np.random.default_rng(seed)
    return x + rng.normal(0, noise_uv, size=x.shape)

# =========================
# 3) 四类异常波形（示意）
#    按你的表格范围设置幅值/持续时间
# =========================

# 棘波：100–200 µV，20–70 ms
# 用较窄的高斯（sigma ~ 6-12 ms）模拟“针尖状”
spike_amp = 160
spike_mu = 80
spike_sigma = 8
spike = gaussian_pulse(t, spike_amp, spike_mu, spike_sigma)

# 尖波：>200 µV，70–200 ms
# 用更宽的高斯（sigma ~ 25-45 ms）模拟“更宽的三角/尖峰”
sharp_amp = 260
sharp_mu = 140
sharp_sigma = 35
sharp = gaussian_pulse(t, sharp_amp, sharp_mu, sharp_sigma)

# 棘慢复合波：先棘波，后接 2–4 Hz 慢波，200–500 ms
spike2_amp = 200
spike2_mu = 120
spike2_sigma = 9
slow_freq = 3.0      # 2–4 Hz
slow_amp = 110
slow_decay = 450     # 衰减
spike_slow = gaussian_pulse(t, spike2_amp, spike2_mu, spike2_sigma) + slow_wave(
    t, slow_amp, start=spike2_mu + 15, freq_hz=slow_freq, decay_ms=slow_decay
)

# 尖慢复合波：尖波 + 慢波叠加，300–600 ms
sharp2_amp = 210
sharp2_mu = 170
sharp2_sigma = 30
slow2_freq = 2.5
slow2_amp = 130
slow2_decay = 550
sharp_slow = gaussian_pulse(t, sharp2_amp, sharp2_mu, sharp2_sigma) + slow_wave(
    t, slow2_amp, start=sharp2_mu + 25, freq_hz=slow2_freq, decay_ms=slow2_decay
)

# 可选：加一点点噪声（论文示意图一般不加更清晰）
# spike = add_baseline_noise(spike, noise_uv=2, seed=1)
# sharp = add_baseline_noise(sharp, noise_uv=2, seed=2)
# spike_slow = add_baseline_noise(spike_slow, noise_uv=2, seed=3)
# sharp_slow = add_baseline_noise(sharp_slow, noise_uv=2, seed=4)

# =========================
# 4) 作图（图2-2）
# =========================
fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)

def style_ax(ax, title):
    ax.set_title(title)
    ax.set_ylabel("Amplitude (µV)")
    ax.grid(True, alpha=0.3)

axes[0].plot(t, spike)
style_ax(axes[0], "Spike  |  100–200 µV, 20–70 ms")

axes[1].plot(t, sharp)
style_ax(axes[1], "Sharp wave  |  >200 µV, 70–200 ms")

axes[2].plot(t, spike_slow)
style_ax(axes[2], "Spike-and-slow complex  |  150–300 µV, 200–500 ms")

axes[3].plot(t, sharp_slow)
style_ax(axes[3], "Sharp-and-slow complex   |  150–300 µV, 300–600 ms")
axes[3].set_xlabel("Time (ms)")

plt.tight_layout()
plt.savefig("Fig2-2_abnormal_waveforms.png", dpi=300)
plt.show()
