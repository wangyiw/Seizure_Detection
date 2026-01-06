import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================
# ✅ 可调参数（都放最上面）
# =========================
# --- 字体/显示 ---
FONT_SANS = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
SHOW_MINUS = False

# --- 数据模式 ---
DATA_MODE = "mock"  # "mock"=按均值生成示意点；"real"=使用真实患者数据（推荐论文用 real）

N_PATIENTS = 23
MOCK_STD = 2.0
RANDOM_SEED = 42

# --- 输出 ---
OUT_DIR = "./images/"
DPI = 300

# --- 箱线图样式 ---
Y_LIM = (70, 100)
POINT_COLOR = "red"
POINT_ALPHA = 0.45
POINT_SIZE = 4
JITTER = 0.18
SHOW_FLIERS = False  # 论文一般可关，但如果你要展示离群点可以 True

# --- 配色：浅色 vs 深色（突出 Proposed）---
LIGHT_COLOR = "#BFD7EA"   # 浅色（可改）
DARK_COLOR  = "#2E5EAA"   # 深色（可改，Proposed 用同色）

# =========================
# 你的表格均值（Acc/%）
# =========================
# 模块消融（你这张图用的 5 组：CWTSI、Sk-Attention、Decision Fusion、DWTCN、None）
MODULE_MEANS = {
    "CWTSI": 85.06,
    "Sk-Attenton1d\nFusion": 85.21,
    "Decision Fusion": 86.28,
    "DWTCN": 84.71,
    "None\n(Proposed)": 88.47,
}

# 损失函数消融（4 组）
LOSS_MEANS = {
    "CE Loss": 84.44,
    "WLCE Loss": 85.37,
    "BayesianIRM\n+CE Loss": 86.59,
    "BayesianIRM\n+WLCE Loss": 88.47,
}

# =========================
# 如果你有真实 23 位患者的 Acc 列表，把它们填到这里（论文推荐）
# 示例格式：每个键对应长度=23的list/np.array
# =========================
MODULE_REAL = {
    # "None\n(Proposed)": [...23个真实acc...],
    # "Decision Fusion": [...],
    # "Sk-Attenton1d\nFusion": [...],
    # "CWTSI": [...],
    # "DWTCN": [...],
}

LOSS_REAL = {
    # "BayesianIRM\n+WLCE Loss": [...23个真实acc...],
    # "BayesianIRM\n+CE Loss": [...],
    # "WLCE Loss": [...],
    # "CE Loss": [...],
}

# =========================
# Matplotlib/Seaborn 设置
# =========================
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = FONT_SANS
plt.rcParams['axes.unicode_minus'] = SHOW_MINUS
np.random.seed(RANDOM_SEED)


def generate_mock_data(mean_val, std=2.0, n=23):
    """仅用于示意：根据均值生成模拟数据（论文最终请替换成真实患者数据）"""
    return np.random.normal(mean_val, std, n)


def build_df_from_means(means_dict, xcol, ycol):
    rows = []
    for name, mean_val in means_dict.items():
        vals = generate_mock_data(mean_val, std=MOCK_STD, n=N_PATIENTS)
        for v in vals:
            rows.append({xcol: name, ycol: float(v)})
    return pd.DataFrame(rows)


def build_df_from_real(real_dict, xcol, ycol):
    rows = []
    for name, arr in real_dict.items():
        arr = np.asarray(arr, dtype=float)
        if len(arr) != N_PATIENTS:
            raise ValueError(f"{name} 的数据长度={len(arr)}，但期望 N_PATIENTS={N_PATIENTS}")
        for v in arr:
            rows.append({xcol: name, ycol: float(v)})
    return pd.DataFrame(rows)


def get_order_with_proposed_first(means_dict, proposed_key):
    """Proposed 放最左，其余按均值从高到低排序"""
    items = [(k, v) for k, v in means_dict.items() if k != proposed_key]
    items_sorted = sorted(items, key=lambda x: x[1], reverse=True)
    return [proposed_key] + [k for k, _ in items_sorted]


def plot_one_box(df, xcol, ycol, order, highlight_label, title, out_path):
    # palette：highlight 深色，其余浅色
    palette = {k: (DARK_COLOR if k == highlight_label else LIGHT_COLOR) for k in order}

    fig, ax = plt.subplots(figsize=(8.8, 5.2), facecolor="white")

    sns.boxplot(
        data=df, x=xcol, y=ycol, order=order,
        palette=palette, showfliers=SHOW_FLIERS,
        ax=ax
    )
    sns.stripplot(
        data=df, x=xcol, y=ycol, order=order,
        color=POINT_COLOR, alpha=POINT_ALPHA, jitter=JITTER, size=POINT_SIZE,
        ax=ax
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.set_ylim(*Y_LIM)
    ax.set_xlabel("")
    ax.set_ylabel("Accuracy (%)")

    # x 轴标签稍微倾斜，避免拥挤
    ax.tick_params(axis='x', labelrotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # --------- 模块消融（单独一张图）---------
    module_x = "Module"
    ycol = "Accuracy (%)"
    proposed_module = "None\n(Proposed)"
    module_order = get_order_with_proposed_first(MODULE_MEANS, proposed_module)

    if DATA_MODE.lower() == "real":
        # 真实数据必须覆盖所有 order 的键
        missing = [k for k in module_order if k not in MODULE_REAL]
        if missing:
            raise ValueError(f"MODULE_REAL 缺少这些组的真实数据：{missing}")
        df_mod = build_df_from_real(MODULE_REAL, module_x, ycol)
    else:
        df_mod = build_df_from_means(MODULE_MEANS, module_x, ycol)

    plot_one_box(
        df=df_mod,
        xcol=module_x,
        ycol=ycol,
        order=module_order,
        highlight_label=proposed_module,
        title="图4-3-3(a) 网络模块消融实验箱型图（Accuracy）",
        out_path=os.path.join(OUT_DIR, "module_ablation_box.png")
    )

    # --------- 损失函数消融（单独一张图）---------
    loss_x = "Loss Function"
    proposed_loss = "BayesianIRM\n+WLCE Loss"
    loss_order = get_order_with_proposed_first(LOSS_MEANS, proposed_loss)

    if DATA_MODE.lower() == "real":
        missing = [k for k in loss_order if k not in LOSS_REAL]
        if missing:
            raise ValueError(f"LOSS_REAL 缺少这些组的真实数据：{missing}")
        df_loss = build_df_from_real(LOSS_REAL, loss_x, ycol)
    else:
        df_loss = build_df_from_means(LOSS_MEANS, loss_x, ycol)

    plot_one_box(
        df=df_loss,
        xcol=loss_x,
        ycol=ycol,
        order=loss_order,
        highlight_label=proposed_loss,
        title="图4-3-3(b) 损失函数消融实验箱型图（Accuracy）",
        out_path=os.path.join(OUT_DIR, "loss_ablation_box.png")
    )

    print("✅ 已生成两张图：")
    print(os.path.join(OUT_DIR, "module_ablation_box.png"))
    print(os.path.join(OUT_DIR, "loss_ablation_box.png"))


if __name__ == "__main__":
    main()
