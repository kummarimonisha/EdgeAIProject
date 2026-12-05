"""Generate figures from results.json.

Produces (PNG + PDF):
  fig_acc_vs_latency  - accuracy vs latency scatter, distinct marker per method
  fig_size            - model size bar chart
  fig_acc_vs_size     - accuracy vs compression (size) trade-off
  fig_tradeoff        - normalized accuracy / size / latency grouped bars
"""

import json
import os

import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

# Large fonts for readability in a two-column report.
plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})

# Distinct marker + color per configuration (rubric: different markers per result).
STYLE = {
    "Baseline (FP32)":        {"marker": "o", "color": "#1f77b4"},
    "Pruned":                 {"marker": "s", "color": "#ff7f0e"},
    "Quantized (INT8)":       {"marker": "^", "color": "#2ca02c"},
    "Distilled":              {"marker": "D", "color": "#d62728"},
    "Prune+Quant":            {"marker": "v", "color": "#9467bd"},
    "Prune+Quant+Distill":    {"marker": "*", "color": "#8c564b"},
}


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name + ".png"))
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"))
    plt.close(fig)


def load():
    with open(os.path.join(RESULTS_DIR, "results.json")) as f:
        return json.load(f)["results"]


def fig_acc_vs_latency(res):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for r in res:
        s = STYLE[r["name"]]
        ax.scatter(r["latency_ms"], r["accuracy"], marker=s["marker"], color=s["color"],
                   s=320, edgecolors="black", linewidths=1.2, label=r["name"], zorder=3)
    ax.set_xlabel("Inference latency (ms, batch=1, CPU)")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title("Accuracy vs. Latency")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", framealpha=0.95)
    _save(fig, "fig_acc_vs_latency")


def fig_size(res):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    names = [r["name"] for r in res]
    sizes = [r.get("compressed_size_mb", r["size_mb"]) for r in res]
    colors = [STYLE[n]["color"] for n in names]
    bars = ax.bar(range(len(names)), sizes, color=colors, edgecolor="black", linewidth=1.2)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Compressed footprint (MB)")
    ax.set_title("Model Footprint by Configuration")
    for b, v in zip(bars, sizes):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                ha="center", va="bottom", fontsize=12)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    _save(fig, "fig_size")


def fig_acc_vs_size(res):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for r in res:
        s = STYLE[r["name"]]
        ax.scatter(r.get("compressed_size_mb", r["size_mb"]), r["accuracy"],
                   marker=s["marker"], color=s["color"],
                   s=320, edgecolors="black", linewidths=1.2, label=r["name"], zorder=3)
    ax.set_xlabel("Compressed footprint (MB)")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title("Accuracy vs. Model Size")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", framealpha=0.95)
    _save(fig, "fig_acc_vs_size")


def fig_tradeoff(res):
    """Grouped bars: normalized accuracy, size, and latency relative to baseline."""
    base = res[0]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    import numpy as np
    names = [r["name"] for r in res]
    acc = [r["accuracy"] / base["accuracy"] for r in res]
    size = [r.get("compressed_size_mb", r["size_mb"]) / base.get("compressed_size_mb", base["size_mb"]) for r in res]
    lat = [r["latency_ms"] / base["latency_ms"] for r in res]
    x = np.arange(len(names))
    w = 0.26
    ax.bar(x - w, acc, w, label="Accuracy (rel.)", color="#1f77b4", edgecolor="black")
    ax.bar(x, size, w, label="Size (rel.)", color="#ff7f0e", edgecolor="black")
    ax.bar(x + w, lat, w, label="Latency (rel.)", color="#2ca02c", edgecolor="black")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Relative to baseline")
    ax.set_title("Normalized Trade-offs (baseline = 1.0)")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    _save(fig, "fig_tradeoff")


def main():
    res = load()
    fig_acc_vs_latency(res)
    fig_size(res)
    fig_acc_vs_size(res)
    fig_tradeoff(res)
    print(f"Figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
