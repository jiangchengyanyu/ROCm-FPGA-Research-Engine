"""Create the ROCm 14B serving scaling figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "analysis" / "rocm_14b_remote_results" / "plot_data" / "model_serving_summary.csv"
OUT_DIR = ROOT / "analysis" / "rocm_14b_remote_results" / "figures"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    order = ["single_gpu_baseline", "tp2_single_task", "tp4_single_task", "tp8_single_task"]
    label_map = {
        "single_gpu_baseline": "1 GPU",
        "tp2_single_task": "TP2",
        "tp4_single_task": "TP4",
        "tp8_single_task": "TP8",
    }
    df = df[df["experiment"].isin(order)].copy()
    df["label"] = pd.Categorical(df["experiment"].map(label_map), ["1 GPU", "TP2", "TP4", "TP8"], ordered=True)
    df = df.sort_values("label")

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65), dpi=300)
    fig.patch.set_facecolor("white")

    x = list(range(len(df)))
    latency_color = "#4C78A8"
    throughput_color = "#D62728"
    edge = "#2B2F33"

    ax = axes[0]
    bars = ax.bar(x, df["mean_latency_s"], width=0.62, color=latency_color, edgecolor=edge, linewidth=0.45)
    ax.plot(x, df["mean_latency_s"], color=edge, linewidth=0.9, marker="o", markersize=3.2, zorder=3)
    ax.set_xticks(x, df["label"])
    ax.set_ylabel("Mean latency (s)")
    ax.set_title("Latency decreases with tensor parallelism", pad=8)
    ax.set_ylim(0, float(df["mean_latency_s"].max()) * 1.24)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.55)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, df["mean_latency_s"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.18, f"{val:.2f}", ha="center", va="bottom", fontsize=7)
    ax.text(-0.12, 1.06, "a", transform=ax.transAxes, fontsize=10, fontweight="bold")
    ax.text(
        0.98,
        0.93,
        "TP8: 2.80x faster\nthan single GPU",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D1D5DB", linewidth=0.6),
    )

    ax = axes[1]
    bars = ax.bar(
        x,
        df["aggregate_output_tokens_per_second"],
        width=0.62,
        color=throughput_color,
        edgecolor=edge,
        linewidth=0.45,
    )
    ax.plot(
        x,
        df["aggregate_output_tokens_per_second"],
        color=edge,
        linewidth=0.9,
        marker="o",
        markersize=3.2,
        zorder=3,
    )
    ax.set_xticks(x, df["label"])
    ax.set_ylabel("Output throughput (tokens/s)")
    ax.set_title("Throughput scales across ROCm GPUs", pad=8)
    ax.set_ylim(0, float(df["aggregate_output_tokens_per_second"].max()) * 1.22)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.55)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, df["aggregate_output_tokens_per_second"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=7)
    ax.text(-0.12, 1.06, "b", transform=ax.transAxes, fontsize=10, fontweight="bold")
    ax.text(
        0.98,
        0.93,
        "TP8: 72.9 tokens/s\n5.51x single GPU",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D1D5DB", linewidth=0.6),
    )

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", length=3, width=0.8, color=edge)

    fig.suptitle("Qwen2.5-14B serving scaling on AMD ROCm/vLLM", y=1.02, fontsize=10, fontweight="bold")
    fig.text(
        0.01,
        -0.03,
        "Data: remote ROCm 14B evidence package, Qwen2.5-14B-Instruct, FP16 vLLM serving.",
        fontsize=6.6,
        color="#4B5563",
    )
    fig.tight_layout(w_pad=2.6)

    for ext in ["png", "svg", "pdf"]:
        fig.savefig(OUT_DIR / f"fig2_serving_scaling_nature.{ext}", bbox_inches="tight")
    print(OUT_DIR / "fig2_serving_scaling_nature.png")


if __name__ == "__main__":
    main()
