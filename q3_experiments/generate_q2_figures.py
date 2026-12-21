import matplotlib
matplotlib.use("Agg")

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES_DIR = Path("q3_experiments/results_v2")
OUT_DIR = Path("overleaf_q3_en")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# IEEE Transactions figure styling: Times New Roman, 4-sided boxed axes, inward ticks, no internal titles
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.0,
    "axes.titlesize": 7.8,
    "axes.labelsize": 8.0,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "axes.linewidth": 0.65,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.grid": True,
    "grid.alpha": 0.30,
    "grid.linewidth": 0.45,
    "grid.linestyle": "--",
    "hatch.linewidth": 0.45,
})

# Colorblind- and grayscale-friendly palette
PALETTE = {
    "QUANT_ET": "#1f4e79",
    "Welch48_Default_ET": "#d95f02",
    "Welch48_Tuned_ET": "#1b9e77",
    "Catch22_ET": "#7570b3",
    "Catch22_Tuned_ET": "#c51b7d",
    "QUANT_Ridge": "#6e6e6e",
}
HATCHES = {
    "QUANT_ET": "",
    "Welch48_Default_ET": "//",
    "Welch48_Tuned_ET": "\\\\",
    "Catch22_ET": "..",
    "Catch22_Tuned_ET": "++",
    "QUANT_Ridge": "xx",
}
SHORT_LABELS = {
    "QUANT_ET": "QUANT+ET",
    "Welch48_Default_ET": "Welch48 Def.",
    "Welch48_Tuned_ET": "Welch48 Tuned",
    "Catch22_ET": "Catch22 (0.1)",
    "Catch22_Tuned_ET": "Catch22 (0.5)",
    "QUANT_Ridge": "QUANT+Ridge",
}

EVAL_ORDER = ["FordA_5Fold", "FordB_5Fold", "CWRU10_5Fold", "CWRU10_LOLO"]
EVAL_LABELS = ["FordA\n(5-Fold)", "FordB\n(5-Fold)", "CWRU-10\n(5-Fold)", "CWRU-10\n(LOLO)"]


def make_fig1(df_sum):
    methods = [
        "QUANT_ET",
        "Welch48_Default_ET",
        "Welch48_Tuned_ET",
        "Catch22_ET",
        "Catch22_Tuned_ET",
        "QUANT_Ridge",
    ]
    x = np.arange(len(EVAL_ORDER))
    w = 0.135

    fig, ax = plt.subplots(figsize=(3.5, 2.60))
    for i, m in enumerate(methods):
        means, stds = [], []
        for ev in EVAL_ORDER:
            row = df_sum[(df_sum["evaluation"] == ev) & (df_sum["method"] == m)].iloc[0]
            means.append(row["macro_f1_mean"])
            stds.append(row["macro_f1_std"])
        ax.bar(
            x + (i - 2.5) * w, means, w, yerr=stds, capsize=1.3,
            color=PALETTE[m], hatch=HATCHES[m], edgecolor="#111111", linewidth=0.40,
            error_kw={"elinewidth": 0.60, "ecolor": "#111111", "capthick": 0.50},
            label=SHORT_LABELS[m], zorder=3,
        )

    ax.axhline(100.0, color="#444444", linestyle=":", linewidth=0.65, zorder=2)
    ax.set_ylim(72, 102.5)
    ax.set_xticks(x)
    ax.set_xticklabels(EVAL_LABELS)
    ax.set_ylabel("Macro-F1 (%)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.48, -0.22), frameon=False, handlelength=1.4, columnspacing=0.75)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.96, bottom=0.31)
    fig.savefig(OUT_DIR / "fig1_cv_f1.png", dpi=600)
    plt.close(fig)


def plot_sens_panel(ax, df_sens, df_sum, ev, show_ylabel=True, sub_label=None, show_ceiling=False):
    mf_order = ["0.1", "sqrt", "0.5"]
    mf_labels = ["0.1\n(4)", "sqrt\n(6)", "0.5\n(24)"]
    x = np.arange(len(mf_order))

    q_row = df_sum[(df_sum["evaluation"] == ev) & (df_sum["method"] == "QUANT_ET")].iloc[0]
    q_mu, q_sd = q_row["macro_f1_mean"], q_row["macro_f1_std"]
    ax.axhline(q_mu, color=PALETTE["QUANT_ET"], linestyle="--", linewidth=0.95, label="QUANT+ET", zorder=2)
    ax.axhspan(q_mu - q_sd, q_mu + q_sd, color=PALETTE["QUANT_ET"], alpha=0.10, zorder=1)
    if show_ceiling:
        ax.axhline(100.0, color="#444444", linestyle=":", linewidth=0.65, zorder=2)

    for nperseg, color, marker, ls, off, lbl in [
        (256, PALETTE["Welch48_Default_ET"], "o", "-", -0.07, "$N_s$=256 (2 seg.)"),
        (128, PALETTE["Welch48_Tuned_ET"], "s", "-", 0.07, "$N_s$=128 (6 seg.)"),
    ]:
        sub = df_sens[(df_sens["evaluation"] == ev) & (df_sens["nperseg"] == nperseg)]
        mus = [sub[sub["max_features"] == mf]["macro_f1_mean"].iloc[0] for mf in mf_order]
        sds = [sub[sub["max_features"] == mf]["macro_f1_std"].iloc[0] for mf in mf_order]
        ax.errorbar(
            x + off, mus, yerr=sds, color=color, marker=marker, markersize=3.8,
            linestyle=ls, linewidth=1.15, capsize=2.2, elinewidth=0.7, capthick=0.65,
            markeredgecolor="#111111", markeredgewidth=0.35, label=lbl, zorder=4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(mf_labels)
    ax.set_xlim(-0.35, 2.35)
    vals = df_sens[df_sens["evaluation"] == ev]
    ymin = min(vals["macro_f1_mean"].min() - vals["macro_f1_std"].max(), q_mu - q_sd) - 0.35
    ymax = max(vals["macro_f1_mean"].max() + vals["macro_f1_std"].max(), q_mu + q_sd) + 0.40
    ax.set_ylim(ymin, min(100.7, ymax))
    if show_ylabel:
        ax.set_ylabel("Macro-F1 (%)")
    if sub_label:
        ax.set_xlabel(sub_label, labelpad=3)


def make_fig2(df_sens, df_sum):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35))
    plot_sens_panel(axes[0], df_sens, df_sum, "FordA_5Fold", show_ylabel=True, sub_label="(a) FordA (5-Fold)")
    plot_sens_panel(axes[1], df_sens, df_sum, "FordB_5Fold", show_ylabel=False, sub_label="(b) FordB (5-Fold)")
    plot_sens_panel(axes[2], df_sens, df_sum, "CWRU10_LOLO", show_ylabel=False, sub_label="(c) CWRU-10 (LOLO)", show_ceiling=True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.52, 0.99), frameon=False, handlelength=1.8, columnspacing=1.5)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.25, wspace=0.18)
    fig.savefig(OUT_DIR / "fig2_sensitivity.png", dpi=600)
    plt.close(fig)


def make_fig3(lat_data):
    extractors = ["Welch48_n128", "Welch48_n256", "QUANT_4469D", "Catch22_22D"]
    ext_labels = ["Welch48\n($N_s$=128)", "Welch48\n($N_s$=256)", "QUANT\n(4,469D)", "Catch22\n(22D)"]
    ds_specs = [
        ("FordA", "FordA", PALETTE["QUANT_ET"], ""),
        ("FordB", "FordB", PALETTE["Welch48_Default_ET"], "//"),
        ("CWRU10", "CWRU-10", PALETTE["Welch48_Tuned_ET"], "\\\\"),
    ]
    x = np.arange(len(extractors))
    w = 0.25
    batch = lat_data["batch"]

    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    for i, (ds, lbl, color, hatch) in enumerate(ds_specs):
        vals = [batch[ds][e]["per_sample_ms"] for e in extractors]
        ax.bar(
            x + (i - 1) * w, vals, w,
            color=color, hatch=hatch, edgecolor="#111111", linewidth=0.45,
            label=lbl, zorder=3,
        )

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(ext_labels)
    ax.set_ylim(0.02, 1.8)
    ax.set_ylabel("Latency (ms/sample, log scale)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.48, -0.23), frameon=False, handlelength=1.4, columnspacing=1.0)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.96, bottom=0.30)
    fig.savefig(OUT_DIR / "fig3_latency.png", dpi=600)
    plt.close(fig)


def make_fig4(df_abl):
    subsets = ["Time_8D", "PSD_8D", "Bandpower_32D", "Spectral_40D", "Full_48D"]
    sub_labels = ["Time\n(8D)", "PSD\n(8D)", "Bands\n(32D)", "Spec.\n(40D)", "Full\n(48D)"]
    x = np.arange(len(subsets))
    w = 0.26

    specs = [
        ("FordA_5Fold", "FordA (5-Fold)", PALETTE["QUANT_ET"], ""),
        ("FordB_5Fold", "FordB (5-Fold)", PALETTE["Welch48_Default_ET"], "//"),
        ("CWRU10_LOLO", "CWRU-10 (LOLO)", PALETTE["Welch48_Tuned_ET"], "\\\\"),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    for i, (ev, lbl, color, hatch) in enumerate(specs):
        sub = df_abl[(df_abl["evaluation"] == ev) & (df_abl["nperseg"] == 128) & (df_abl["max_features"] == "0.5")]
        mus = [sub[sub["subset"] == g]["macro_f1_mean"].iloc[0] for g in subsets]
        sds = [sub[sub["subset"] == g]["macro_f1_std"].iloc[0] for g in subsets]
        ax.bar(
            x + (i - 1) * w, mus, w, yerr=sds, capsize=1.6,
            color=color, hatch=hatch, edgecolor="#111111", linewidth=0.45,
            error_kw={"elinewidth": 0.65, "ecolor": "#111111", "capthick": 0.55},
            label=lbl, zorder=3,
        )

    ax.axhline(100.0, color="#444444", linestyle=":", linewidth=0.65, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(sub_labels)
    ax.set_ylim(60, 105)
    ax.set_ylabel("Macro-F1 (%)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.48, -0.22), frameon=False, handlelength=1.4, columnspacing=0.8)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.96, bottom=0.29)
    fig.savefig(OUT_DIR / "fig4_ablation.png", dpi=600)
    plt.close(fig)


def draw_cm(ax, cm, labels, xlabel=None, ylabel=None, sub_label=None, cmap="Blues", fontsize_cell=7.0, is_10class=False, show_xticklabels=True):
    cm = np.asarray(cm, dtype=float)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    norm = cm / row_sums
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1, aspect="equal")
    n = len(labels)
    for i in range(n):
        for j in range(n):
            cnt = int(cm[i, j])
            if not is_10class:
                txt = f"{cnt}\n({norm[i, j]*100:.1f}%)"
            else:
                txt = f"{cnt}" if cnt > 0 else ""
            if txt:
                ax.text(
                    j, i, txt, ha="center", va="center",
                    fontsize=fontsize_cell,
                    color="white" if norm[i, j] > 0.5 else "#111111",
                    fontweight="bold" if i == j else "normal",
                )
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    if show_xticklabels:
        ax.set_xticklabels(labels, rotation=45 if is_10class else 0, ha="right" if is_10class else "center", fontsize=6.4 if is_10class else 7.0)
    else:
        ax.set_xticklabels([])
    ax.set_yticklabels(labels, fontsize=6.4 if is_10class else 7.0)
    ax.tick_params(top=False, right=False, direction="out", length=2.0 if show_xticklabels else 0.0)
    ax.grid(False)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7.3, labelpad=2)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=7.3, labelpad=2)
    if sub_label:
        ax.text(0.5, 1.04, sub_label, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.3)


def make_fig5(cm_data):
    cms = cm_data["cms"]
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.25))
    draw_cm(axes[0, 0], cms["FordA_5Fold"]["QUANT_ET"], ["-1", "+1"], ylabel="True label", sub_label="(a) FordA: QUANT+ET", fontsize_cell=6.8, show_xticklabels=False)
    draw_cm(axes[0, 1], cms["FordA_5Fold"]["Welch48_Tuned_ET"], ["-1", "+1"], sub_label="(b) FordA: Welch48 Tuned", fontsize_cell=6.8, show_xticklabels=False)
    draw_cm(axes[1, 0], cms["FordB_5Fold"]["QUANT_ET"], ["-1", "+1"], xlabel="Predicted label", ylabel="True label", sub_label="(c) FordB: QUANT+ET", fontsize_cell=6.8)
    draw_cm(axes[1, 1], cms["FordB_5Fold"]["Welch48_Tuned_ET"], ["-1", "+1"], xlabel="Predicted label", sub_label="(d) FordB: Welch48 Tuned", fontsize_cell=6.8)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.93, bottom=0.11, hspace=0.26, wspace=0.22)
    fig.savefig(OUT_DIR / "fig5_cm_binary.png", dpi=600)
    plt.close(fig)


def make_fig6(cm_data):
    cms = cm_data["cms"]
    cwru_labels = cm_data["cwru_classes"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.25))
    draw_cm(ax1, cms["CWRU10_LOLO"]["QUANT_ET"], cwru_labels, xlabel="Predicted label", ylabel="True label", sub_label="(a) QUANT+ExtraTrees (66 errors)", cmap="Blues", fontsize_cell=5.8, is_10class=True)
    draw_cm(ax2, cms["CWRU10_LOLO"]["Welch48_Tuned_ET"], cwru_labels, xlabel="Predicted label", sub_label="(b) Welch48 Tuned (19 errors)", cmap="Greens", fontsize_cell=5.8, is_10class=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.19, wspace=0.18)
    fig.savefig(OUT_DIR / "fig6_cm_cwru_lolo.png", dpi=600)
    plt.close(fig)


def main():
    obsolete = [
        "fig1_multidataset_f1.png",
        "fig2_welch_sensitivity.png",
        "fig3_confusion_oof.png",
        "fig4_ablation_latency.png",
        "fig2_sens_ford.png",
        "fig3_sens_cwru.png",
        "fig5_latency.png",
        "fig6_cm_binary.png",
        "fig7_cm_cwru_lolo.png",
    ]
    for old in obsolete:
        p = OUT_DIR / old
        if p.exists():
            p.unlink()

    df_sum = pd.read_csv(RES_DIR / "cv_all_summary.csv")
    df_sens = pd.read_csv(RES_DIR / "welch_sensitivity_all.csv", dtype={"max_features": str})
    df_abl = pd.read_csv(RES_DIR / "ablation_all.csv", dtype={"max_features": str})
    cm_data = json.loads((RES_DIR / "oof_confusion_matrices.json").read_text(encoding="utf-8"))
    lat_data = json.loads((RES_DIR / "latency_v2.json").read_text(encoding="utf-8"))

    make_fig1(df_sum)
    make_fig2(df_sens, df_sum)
    make_fig3(lat_data)
    make_fig4(df_abl)
    make_fig5(cm_data)
    make_fig6(cm_data)
    print("Generated fig1..fig6 (IEEE standard, 600 DPI) in", OUT_DIR)


if __name__ == "__main__":
    main()
