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
    sens = np.asarray(sens, dtype=float) / 100.0
    spec = np.asarray(spec, dtype=float) / 100.0
    assert sens.size == 5 and spec.size == 5, "sens/spec 必须各有 5 个值（五折）"

    # Row-normalized confusion matrix:
    # True Normal:  [TNR, FPR] = [Spe, 1-Spe]
    # True Seizure: [FNR, TPR] = [1-Sen, Sen]
    cms = []
    for se, sp in zip(sens, spec):
        cm = np.array([
            [sp, 1.0 - sp],
            [1.0 - se, se]
        ], dtype=float)
        cms.append(cm)

    plt.rcParams.update({
        "font.size": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.8,
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
    })

    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.1), constrained_layout=True)

    vmin, vmax = 0.0, 1.0
    for ax, cm in zip(axes, cms):
        ax.imshow(cm, cmap=cmap, vmin=vmin, vmax=vmax)

        # Only keep tick labels (Normal/Seizure)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names, rotation=35, ha="right")
        ax.set_yticklabels(class_names)

        # No axis titles / no subplot titles
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")

        # White grid lines
        ax.set_xticks(np.arange(-.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 2, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
        ax.tick_params(which="minor", bottom=False, left=False)

        # Numeric only (0.xx), not percent
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                txt = f"{val:.{digits}f}"
                color = "white" if val > 0.5 else "black"
                ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=10)

    # No suptitle
    plt.savefig(save_png, bbox_inches="tight")
    plt.savefig(save_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_png}")
    print(f"Saved: {save_pdf}")


if __name__ == "__main__":
    # ============ SIENA 表4（你的实验数据）============
    sen = [81.34, 62.08, 61.98, 67.52, 80.59]   # Sen/%
    spe = [97.26, 92.19, 94.58, 94.59, 94.06]   # Spe/%

    plot_5fold_confmat_from_senspec_pure(
        sens=sen,
        spec=spe,
        class_names=("Normal", "Seizure"),
        cmap="Blues",
        save_png="images/cm_siena_5fold_pure.png",
        save_pdf="images/cm_siena_5fold_pure.pdf",
        dpi=300,
        digits=2
    )
