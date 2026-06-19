"""Starter plotting script for ROCm 14B publication-style figures.

Install plotting dependencies before running:

    pip install pandas matplotlib seaborn

The script reads normalized tables produced by prepare_rocm14b_plot_data.py and
writes PNG/SVG figures into analysis/rocm_14b_remote_results/figures.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "analysis" / "rocm_14b_remote_results" / "plot_data"
FIG_DIR = ROOT / "analysis" / "rocm_14b_remote_results" / "figures"


def require_plotting_stack():
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
        import seaborn as sns
    except ImportError as exc:
        raise SystemExit(
            "Missing plotting dependency. Run: pip install pandas matplotlib seaborn"
        ) from exc
    return pd, plt, sns


def apply_style(plt, sns) -> dict:
    config_path = DATA_DIR / "plot_config_nature.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    sns.set_theme(style="white", context="paper")
    for key, value in (config.get("matplotlib_rc") or {}).items():
        plt.rcParams[key] = value
    plt.rcParams["font.family"] = config.get("font_family", "Arial")
    return config


def savefig(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    fig.savefig(FIG_DIR / f"{name}.svg")


def plot_serving_scaling(pd, plt, sns, config) -> None:
    df = pd.read_csv(DATA_DIR / "model_serving_summary.csv")
    keep = ["single_gpu_baseline", "tp2_single_task", "tp4_single_task", "tp8_single_task"]
    df = df[df["experiment"].isin(keep)].copy()
    order = keep
    df["label"] = df["experiment"].map(
        {
            "single_gpu_baseline": "1 GPU",
            "tp2_single_task": "TP2",
            "tp4_single_task": "TP4",
            "tp8_single_task": "TP8",
        }
    )
    df["label"] = pd.Categorical(df["label"], ["1 GPU", "TP2", "TP4", "TP8"], ordered=True)
    df = df.sort_values("label")

    colors = config.get("colors", {})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    sns.barplot(data=df, x="label", y="mean_latency_s", ax=axes[0], color=colors.get("tensor_parallel", "#F58518"))
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Mean latency (s)")
    axes[0].set_title("Latency")

    sns.barplot(
        data=df,
        x="label",
        y="aggregate_output_tokens_per_second",
        ax=axes[1],
        color=colors.get("rocm_accent", "#ED1C24"),
    )
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Output throughput (tok/s)")
    axes[1].set_title("Throughput")
    fig.suptitle("Qwen2.5-14B serving on ROCm")
    fig.tight_layout()
    savefig(fig, "fig2_serving_scaling")


def plot_dp8_agent(pd, plt, sns, config) -> None:
    tasks = pd.read_csv(DATA_DIR / "dp8_tasks.csv")
    summary = pd.read_csv(DATA_DIR / "dp8_summary.csv")
    tasks = tasks[tasks["variant"] == "dp8_current"].copy()
    colors = config.get("colors", {})

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    sns.boxplot(data=tasks, x="task_type", y="latency_s", ax=axes[0], color="#D9E2EC", fliersize=2)
    sns.stripplot(data=tasks, x="task_type", y="latency_s", hue="passed_numeric", ax=axes[0], size=3, jitter=0.18)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("End-to-end latency (s)")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(title="Passed", frameon=False, loc="upper right")

    sns.barplot(data=summary, x="variant", y="pass_rate", ax=axes[1], color=colors.get("data_parallel", "#54A24B"))
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Pass rate")
    axes[1].set_ylim(0, 1)
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].set_title("DP8 snapshots")
    fig.suptitle("8-GPU FPGA/HLS agent benchmark")
    fig.tight_layout()
    savefig(fig, "fig3_dp8_agent")


def plot_vllm_sweep(pd, plt, sns, config) -> None:
    df = pd.read_csv(DATA_DIR / "vllm_sweep_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    sns.lineplot(data=df, x="concurrency", y="aggregate_output_tokens_per_second", hue="max_tokens", marker="o", ax=axes[0])
    axes[0].set_xlabel("Concurrency")
    axes[0].set_ylabel("Aggregate output tok/s")
    axes[0].legend(title="Max tokens", frameon=False)

    sns.lineplot(data=df, x="concurrency", y="mean_latency_s", hue="max_tokens", marker="o", ax=axes[1])
    axes[1].set_xlabel("Concurrency")
    axes[1].set_ylabel("Mean latency (s)")
    axes[1].legend(title="Max tokens", frameon=False)
    fig.suptitle("vLLM/ROCm request sweep")
    fig.tight_layout()
    savefig(fig, "fig4_vllm_sweep")


def plot_vram_boundary(pd, plt, sns, config) -> None:
    df = pd.read_csv(DATA_DIR / "vram_stress.csv")
    fig, ax = plt.subplots(figsize=(3.54, 2.6))
    sns.scatterplot(
        data=df,
        x="prompt_words",
        y="mean_latency_s",
        hue="success_rate",
        style="variant",
        size="concurrency",
        sizes=(40, 110),
        palette="viridis",
        ax=ax,
    )
    ax.set_xlabel("Prompt length (words)")
    ax.set_ylabel("Mean latency (s)")
    ax.set_title("Context boundary test")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    savefig(fig, "fig5_vram_context_boundary")


def plot_profile_stage(pd, plt, sns, config) -> None:
    df = pd.read_csv(DATA_DIR / "profile_stage_breakdown.csv")
    df = df[df["stage"] != "end_to_end"].copy()
    fig, ax = plt.subplots(figsize=(3.54, 2.4))
    sns.barplot(data=df, x="stage", y="mean_s", ax=ax, color=config.get("colors", {}).get("neutral", "#6B7280"))
    ax.set_xlabel("")
    ax.set_ylabel("Mean stage time (s)")
    ax.set_title("Agent stage profile")
    fig.tight_layout()
    savefig(fig, "supp_stage_breakdown")


def main() -> None:
    pd, plt, sns = require_plotting_stack()
    config = apply_style(plt, sns)
    plot_serving_scaling(pd, plt, sns, config)
    plot_dp8_agent(pd, plt, sns, config)
    plot_vllm_sweep(pd, plt, sns, config)
    plot_vram_boundary(pd, plt, sns, config)
    plot_profile_stage(pd, plt, sns, config)
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
