"""Plot archived action-representation diagnostics; no fitting or selection."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    run = root / "runs/action-representation-2026-10-30/fit"
    report = root / "reports/action-representation-2026-10-30"
    results = json.loads((report / "results.json").read_text())
    colors = {"absolute": "#176B87", "relative": "#BC572A"}
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 180})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    for rep, color in colors.items():
        curves = []
        for seed in [11, 22, 33]:
            history = json.loads((run / f"fit16-{rep}-{seed}.json").read_text())["history"]
            steps = [h["updates"] for h in history]
            values = [h["train"]["difference_mse"] for h in history]
            curves.append(values)
            axes[0].plot(steps, values, color=color, alpha=.25, linewidth=1)
        axes[0].plot(steps, np.mean(curves, axis=0), color=color, linewidth=2.4,
                     marker="o", markersize=3.5, label=rep.capitalize())
    axes[0].set(yscale="log", xlabel="Full-batch updates (same budget)",
                ylabel="Training action-difference MSE",
                title="16 training states: easier target fitting")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=.15)
    axes[0].text(.98, .96, "Thick: mean of 3 members\nThin: individual members",
                 transform=axes[0].transAxes, ha="right", va="top", fontsize=9)
    for seed in [11, 22, 33]:
        pair = [results["members"][f"development-{rep}-{seed}"]["selected_metrics"]
                ["selection"]["difference_mse"] for rep in colors]
        axes[1].plot([0, 1], pair, color="#AAAAAA", linewidth=1, zorder=1)
        for x, (rep, color) in enumerate(colors.items()):
            axes[1].scatter(x, pair[x], color=color, s=25, zorder=2)
    for x, (rep, color) in enumerate(colors.items()):
        val = results["ensembles"][rep]["selection"]["difference_mse"]
        axes[1].scatter(x, val, marker="D", color=color, edgecolor="white", s=100, zorder=3)
    with np.load(root / "runs/loss-strength-2026-10-30-inputs/development.npz") as arrays:
        q = arrays["selection_y"].mean(-1)
        zero_mse = np.mean((q[:, 1:] - q[:, :1]) ** 2)
    axes[1].axhline(zero_mse, color="#666666", linestyle="--", linewidth=1)
    axes[1].set(xticks=[0, 1], xticklabels=["Absolute", "Relative"], xlim=(-.4, 1.4),
                ylim=(.11830, .11925), ylabel="Selection action-difference MSE (zoomed)",
                title="32 selection states: small error change")
    axes[1].ticklabel_format(axis="y", style="plain", useOffset=False)
    axes[1].legend(handles=[
        Line2D([], [], color="#AAAAAA", marker="o", markersize=4, label="Selected members (paired)"),
        Line2D([], [], color="#444444", marker="D", linestyle="none", label="Logit ensemble"),
        Line2D([], [], color="#666666", linestyle="--", label="Zero-effect comparator")],
        loc="upper right", frameon=False, fontsize=9)
    axes[1].grid(axis="y", alpha=.15)
    fig.suptitle("Relative inputs improve fitting; useful action ranking is still unestablished", fontsize=15)
    fig.text(.5, .035, "Development diagnostics only. Selection states choose checkpoints; they are not a fresh test.\n"
             "Same information, capacity and physical scales; equivalent initial functions. No new simulator outcomes.",
             ha="center", fontsize=10, color="#444444")
    fig.tight_layout(rect=(0, .12, 1, .94), w_pad=2.7)
    fig.savefig(report / "comparison.png")
    fig.savefig(report / "comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
