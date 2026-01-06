import numpy as np
import matplotlib.pyplot as plt

def plot_5fold_confmat_from_senspec_pure(
    sens, spec,
    class_names=("Normal", "Seizure"),
    cmap="Blues",
    save_png="cm_5fold_row_pure.png",
    save_pdf="cm_5fold_row_pure.pdf",
    dpi=300,
    digits=2
):
    """
    纯论文拼图风格：
    - 5个混淆矩阵一字排开
    - 无 colorbar
    - 无任何标题（含 suptitle / fold 标题）
    - 无 'True label' / 'Predicted label'
    - 只保留 x/y 刻度文字（Normal/Seizure）和格内数值(0.xx)
    """
    sens = np.asarray(sens, dtype=float) / 100.0
    spec = np.asarray(spec, dtype=float) / 100.0
    assert sens.size == 5 and spec.size == 5, "sens/spec 必须各有 5 个值（五折）"

    # 生成 5 个 2×2（行归一化）混淆矩阵
    cms = []
    for se, sp in zip(sens, spec):
        cm = np.array([
            [sp, 1.0 - sp],      # True Normal row: [TNR, FPR]
            [1.0 - se, se]       # True Seizure row: [FNR, TPR]
        ], dtype=float)
        cms.append(cm)

    # 论文风格参数
    plt.rcParams.update({
        "font.size": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.8,
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
    })

    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.1), constrained_layout=True)

    vmin, vmax = 0.0, 1.0  # 行归一化固定范围

    for ax, cm in zip(axes, cms):
        ax.imshow(cm, cmap=cmap, vmin=vmin, vmax=vmax)

        # 只保留刻度（Normal/Seizure）
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names, rotation=35, ha="right")
        ax.set_yticklabels(class_names)

        # ✅ 不要坐标轴标题
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")

        # 白色分割线（更像论文）
        ax.set_xticks(np.arange(-.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 2, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
        ax.tick_params(which="minor", bottom=False, left=False)

        # 格内只显示数字 0.xx（非百分比）
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                txt = f"{val:.{digits}f}"
                color = "white" if val > 0.5 else "black"
                ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=10)

    # ✅ 不要任何总标题
    # fig.suptitle(...)  # 不写

    plt.savefig(save_png, bbox_inches="tight")
    plt.savefig(save_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_png}")
    print(f"Saved: {save_pdf}")


if __name__ == "__main__":
    # 例子：CHB-MIT 表3
    sen = [90.29, 81.30, 90.19, 80.30, 85.02]
    spe = [88.26, 90.70, 86.92, 97.01, 94.65]
    plot_5fold_confmat_from_senspec_pure(
        sens=sen,
        spec=spe,
        class_names=("Normal", "Seizure"),
        cmap="Blues",
        save_png="images/cm_chbmit_5fold_pure.png",
        save_pdf="images/cm_chbmit_5fold_pure.pdf",
        dpi=300,
        digits=2
    )
