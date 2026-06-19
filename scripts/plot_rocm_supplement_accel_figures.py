from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patches


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["legend.frameon"] = False
plt.rcParams["figure.facecolor"] = "white"


ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT / "analysis" / "rocm_supplement_20260618" / "accel_compare" / "project" / "benchmark" / "results"
INF = SUPP / "inference_accel"
OUT = ROOT / "analysis" / "paper_nature_figures_v2_20260619"
FIG = OUT / "figures"
SRC = OUT / "source_data"

RUNS = {
    "14B": "20260618_181344",
    "32B": "20260618_183740",
}
PROFILES = ["baseline", "prefix", "prefix_prefill"]
PROFILE_LABELS = {
    "baseline": "baseline\nseq=1",
    "prefix": "prefix\nseq=4",
    "prefix_prefill": "prefix+prefill\nseq=8",
}
PROFILE_SHORT = {
    "baseline": "baseline",
    "prefix": "prefix",
    "prefix_prefill": "prefix+prefill",
}

COL = {
    "ink": "#262A2F",
    "muted": "#707988",
    "grid": "#E6E8EB",
    "panel": "#F7F8FA",
    "blue": "#1E5AA8",
    "blue_soft": "#DCE9FA",
    "teal": "#13B889",
    "teal_soft": "#DDF3ED",
    "violet": "#8066C2",
    "violet_soft": "#F1ECFA",
    "gold": "#DDAA32",
    "gold_soft": "#FFF4D6",
    "red": "#C84E4A",
    "gray": "#B8BEC7",
}


def ensure_dirs() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    SRC.mkdir(parents=True, exist_ok=True)


def add_label(ax, label, x=-0.06, y=1.02) -> None:
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9, fontweight="bold", color=COL["ink"])


def style_axis(ax, grid_axis="y") -> None:
    ax.tick_params(colors=COL["muted"], labelsize=7, length=2.5, width=0.7)
    ax.spines["left"].set_color("#BFC5CE")
    ax.spines["bottom"].set_color("#BFC5CE")
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=COL["grid"], linewidth=0.6, zorder=0)


def save_fig(fig, stem: str, width=10.7, height=6.4) -> None:
    fig.set_size_inches(width, height)
    for ext, kw in {
        "svg": {},
        "pdf": {},
        "png": {"dpi": 300},
        "tiff": {"dpi": 600},
    }.items():
        fig.savefig(FIG / f"{stem}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


def rounded_box(ax, xy, wh, fc, ec, lw=0.9):
    box = patches.FancyBboxPatch(
        xy, wh[0], wh[1],
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    return box


def collect_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summaries = []
    details = []
    prefix_rows = []

    for model, run in RUNS.items():
        summary = pd.read_csv(INF / run / "inference_accel_summary.csv")
        summary = summary[summary["profile"].isin(PROFILES)].copy()
        summary["model_size"] = model
        summary["run_id"] = run
        summaries.append(summary)

        for profile in PROFILES:
            d = INF / run / profile
            detail_path = d / "vllm_sweep_detail.csv"
            if detail_path.exists():
                df = pd.read_csv(detail_path)
                grouped = (
                    df.groupby(["concurrency", "max_tokens"], as_index=False)
                    .agg(
                        success_rate=("ok", "mean"),
                        elapsed_s=("latency_s", "max"),
                        mean_latency_s=("latency_s", "mean"),
                        output_tokens_total=("output_tokens", "sum"),
                    )
                )
                grouped["aggregate_output_tokens_per_second"] = grouped["output_tokens_total"] / grouped["elapsed_s"]
                grouped["model_size"] = model
                grouped["profile"] = profile
                details.append(grouped)

            prefix_path = d / "prefix_cache" / "prefix_cache_detail.csv"
            if prefix_path.exists():
                pf = pd.read_csv(prefix_path)
                phase_map = {
                    "unique_prefix_control": "unique",
                    "shared_round_1_cold": "shared cold",
                    "shared_round_2_warm": "shared warm2",
                    "shared_round_3_warm": "shared warm3",
                }
                agg = pf.groupby("phase", as_index=False).agg(
                    success_rate=("ok", "mean"),
                    mean_latency_s=("latency_s", "mean"),
                    std_latency_s=("latency_s", "std"),
                    mean_tokens_per_second=("tokens_per_second", "mean"),
                )
                agg["phase_label"] = agg["phase"].map(phase_map).fillna(agg["phase"])
                agg["model_size"] = model
                agg["profile"] = profile
                prefix_rows.append(agg)

    summary_df = pd.concat(summaries, ignore_index=True)
    detail_df = pd.concat(details, ignore_index=True)
    prefix_df = pd.concat(prefix_rows, ignore_index=True)

    # Clean and calculate ratios against per-model baseline.
    summary_df = summary_df[summary_df["sweep_success_rate"].eq(1.0)].copy()
    baseline = summary_df[summary_df["profile"] == "baseline"].set_index("model_size")
    summary_df["throughput_speedup_vs_baseline"] = summary_df.apply(
        lambda r: r["sweep_best_aggregate_output_tokens_per_second"] /
        baseline.loc[r["model_size"], "sweep_best_aggregate_output_tokens_per_second"],
        axis=1,
    )
    summary_df["latency_reduction_vs_baseline"] = summary_df.apply(
        lambda r: baseline.loc[r["model_size"], "sweep_mean_latency_s"] / r["sweep_mean_latency_s"],
        axis=1,
    )

    return summary_df, detail_df, prefix_df


def copy_source_files() -> None:
    files = [
        SUPP / "14b_32b_inference_accel_comparison_20260618_185442.md",
        SUPP / "14b_full50_accel_conclusion_20260618_175456.md",
        SUPP / "8gpu_parallel_14b_full50_accel_20260618_173506" / "e2e_8gpu_summary.json",
        SUPP / "8gpu_parallel_14b_full50_accel_20260618_173506" / "e2e_8gpu_merged.csv",
    ]
    for model, run in RUNS.items():
        files.append(INF / run / "inference_accel_summary.csv")
        for profile in PROFILES:
            files.append(INF / run / profile / "vllm_sweep_detail.csv")
            files.append(INF / run / profile / "prefix_cache" / "prefix_cache_detail.csv")
            files.append(INF / run / profile / "startup.json")
    for p in files:
        if p.exists():
            safe_name = p.relative_to(SUPP).as_posix().replace("/", "__")
            shutil.copy2(p, SRC / safe_name)


def write_clean_tables(summary_df: pd.DataFrame, detail_df: pd.DataFrame, prefix_df: pd.DataFrame) -> None:
    summary_df.to_csv(SRC / "supplement_inference_accel_summary_clean.csv", index=False)
    detail_df.to_csv(SRC / "supplement_inference_accel_detail_clean.csv", index=False)
    prefix_df.to_csv(SRC / "supplement_prefix_cache_clean.csv", index=False)


def figure_5(summary_df: pd.DataFrame, detail_df: pd.DataFrame, prefix_df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(10.8, 6.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.78, 1.0], hspace=0.48, wspace=0.38)
    ax_top = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[1, 2])

    best = summary_df[summary_df["profile"] == "prefix_prefill"].set_index("model_size")
    ax_top.set_axis_off()
    add_label(ax_top, "a", x=0.0, y=1.02)
    ax_top.text(0.05, 0.98, "ROCm service-layer acceleration is reproducible on 14B and 32B models",
                transform=ax_top.transAxes, fontsize=11, fontweight="bold", color=COL["ink"], va="top")
    ax_top.text(0.05, 0.81,
                "Prefix scheduling and chunked prefill transform the same TP8 service from serial-like decoding to high-throughput batched serving.",
                transform=ax_top.transAxes, fontsize=7.5, color=COL["muted"], va="top")
    tiles = [
        ("14B throughput", f"{best.loc['14B','throughput_speedup_vs_baseline']:.2f}x",
         "75.1 -> 501.3 tokens/s", COL["blue"], COL["blue_soft"]),
        ("14B latency", f"{best.loc['14B','latency_reduction_vs_baseline']:.2f}x",
         "8.55s -> 2.99s mean", COL["teal"], COL["teal_soft"]),
        ("32B throughput", f"{best.loc['32B','throughput_speedup_vs_baseline']:.2f}x",
         "36.5 -> 254.0 tokens/s", COL["violet"], COL["violet_soft"]),
        ("32B latency", f"{best.loc['32B','latency_reduction_vs_baseline']:.2f}x",
         "17.56s -> 5.94s mean", COL["gold"], COL["gold_soft"]),
    ]
    for i, (title, value, sub, edge, face) in enumerate(tiles):
        x = 0.06 + i * 0.225
        rounded_box(ax_top, (x, 0.18), (0.19, 0.45), face, edge)
        ax_top.text(x + 0.095, 0.53, title, transform=ax_top.transAxes,
                    ha="center", va="center", fontsize=6.9, fontweight="bold", color=COL["ink"])
        ax_top.text(x + 0.095, 0.38, value, transform=ax_top.transAxes,
                    ha="center", va="center", fontsize=18, fontweight="bold", color=edge)
        ax_top.text(x + 0.095, 0.24, sub, transform=ax_top.transAxes,
                    ha="center", va="center", fontsize=6.3, color=COL["muted"])

    # Throughput by profile.
    add_label(ax_b, "b")
    x = np.arange(len(PROFILES))
    offsets = [-0.15, 0.15]
    colors = {"14B": COL["blue"], "32B": COL["violet"]}
    for off, model in zip(offsets, ["14B", "32B"]):
        vals = [summary_df[(summary_df["model_size"] == model) & (summary_df["profile"] == p)]["sweep_best_aggregate_output_tokens_per_second"].iloc[0] for p in PROFILES]
        ax_b.bar(x + off, vals, width=0.28, color=colors[model], label=model, zorder=3)
        for xi, v in zip(x + off, vals):
            ax_b.text(xi, v + max(vals) * 0.035, f"{v:.0f}", ha="center", fontsize=6.2, color=colors[model])
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([PROFILE_LABELS[p] for p in PROFILES])
    ax_b.set_ylabel("Best aggregate output tokens/s")
    ax_b.set_title("Throughput increases with serving profile", loc="left", fontsize=8, fontweight="bold")
    ax_b.legend(fontsize=6.5, loc="upper left")
    style_axis(ax_b)

    # Latency by profile.
    add_label(ax_c, "c")
    for model, color in colors.items():
        vals = [summary_df[(summary_df["model_size"] == model) & (summary_df["profile"] == p)]["sweep_mean_latency_s"].iloc[0] for p in PROFILES]
        ax_c.plot(x, vals, marker="o", lw=2.0, color=color, label=model)
        for xi, v in zip(x, vals):
            ax_c.text(xi, v + (0.45 if model == "32B" else -0.65), f"{v:.1f}s",
                      ha="center", fontsize=6.3, color=color)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([PROFILE_LABELS[p] for p in PROFILES])
    ax_c.set_ylabel("Mean sweep latency (s)")
    ax_c.set_title("Mean latency falls in both model sizes", loc="left", fontsize=8, fontweight="bold")
    ax_c.legend(fontsize=6.5, loc="upper right")
    style_axis(ax_c)

    # Prefix cache microbenchmark on best profile.
    add_label(ax_d, "d")
    phases = ["unique", "shared cold", "shared warm2", "shared warm3"]
    phase_x = np.arange(len(phases))
    for model, color in colors.items():
        df = prefix_df[(prefix_df["model_size"] == model) & (prefix_df["profile"] == "prefix_prefill")]
        vals = [df[df["phase_label"] == ph]["mean_latency_s"].iloc[0] for ph in phases]
        vals_norm = vals[0] / np.array(vals)
        ax_d.plot(phase_x, vals_norm, marker="o", lw=2.0, color=color, label=model)
        offset = 0.027 if model == "14B" else -0.033
        ax_d.text(phase_x[-1], vals_norm[-1] + offset, f"{vals_norm[-1]:.2f}x",
                  ha="center", fontsize=6.4, color=color)
    ax_d.axhline(1.0, color=COL["gray"], lw=0.8, ls="--")
    ax_d.set_xticks(phase_x)
    ax_d.set_xticklabels(["unique", "shared\ncold", "warm\nround 2", "warm\nround 3"])
    ax_d.set_ylabel("Speedup vs unique-prefix control")
    ax_d.set_ylim(0.92, 1.24)
    ax_d.set_title("Shared long prefixes give a modest reuse gain", loc="left", fontsize=8, fontweight="bold")
    ax_d.legend(fontsize=6.5, loc="upper left")
    style_axis(ax_d)

    save_fig(fig, "fig5_rocm_inference_acceleration_v2", 10.8, 6.7)


def figure_s1(summary_df: pd.DataFrame, detail_df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(10.6, 6.1))
    gs = fig.add_gridspec(2, 2, hspace=0.46, wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    colors = {"baseline": COL["gray"], "prefix": COL["blue"], "prefix_prefill": COL["teal"]}
    for ax, model, label in [(ax_a, "14B", "a"), (ax_b, "32B", "b")]:
        add_label(ax, label)
        df = detail_df[(detail_df["model_size"] == model) & (detail_df["max_tokens"] == 256)]
        for profile in PROFILES:
            sub = df[df["profile"] == profile].sort_values("concurrency")
            ax.plot(sub["concurrency"], sub["aggregate_output_tokens_per_second"],
                    marker="o", lw=2.0, color=colors[profile], label=PROFILE_SHORT[profile])
        ax.set_xlabel("Concurrency, max_tokens=256")
        ax.set_ylabel("Aggregate output tokens/s")
        ax.set_title(f"{model} throughput scaling", loc="left", fontsize=8, fontweight="bold")
        ax.set_xticks([1, 2, 4, 8])
        ax.legend(fontsize=6.2, loc="upper left")
        style_axis(ax)

    # Full50 stability: old baseline from previous final report vs new accel-enabled run.
    add_label(ax_c, "c")
    labels = ["previous\n14B full50", "accel-enabled\n14B full50"]
    passed = [46, 46]
    failed = [4, 4]
    x = np.arange(2)
    ax_c.bar(x, passed, color=COL["teal"], zorder=3, label="passed")
    ax_c.bar(x, failed, bottom=passed, color=COL["red"], zorder=3, label="failed")
    for xi, p in zip(x, passed):
        ax_c.text(xi, 52.0, f"{p}/50", ha="center", fontsize=7.5, fontweight="bold", color=COL["ink"])
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(labels)
    ax_c.set_ylim(0, 57)
    ax_c.set_ylabel("Tasks")
    ax_c.set_title("Agent quality remains stable", loc="left", fontsize=8, fontweight="bold")
    ax_c.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.02, 1.02), ncol=2)
    style_axis(ax_c)

    add_label(ax_d, "d")
    metric_labels = ["wall time", "task-parallel\nspeedup", "aggregate\ntokens/s"]
    old = np.array([766.302, 6.0471, 57.2294])
    new = np.array([810.46, 5.5058, 54.0656])
    pct = (new - old) / old * 100
    colors_delta = [COL["red"] if v > 0 and i == 0 else (COL["red"] if v < 0 else COL["teal"]) for i, v in enumerate(pct)]
    ax_d.axhline(0, color=COL["gray"], lw=0.8)
    ax_d.bar(np.arange(len(pct)), pct, color=colors_delta, zorder=3)
    for i, v in enumerate(pct):
        ax_d.text(i, v + (0.8 if v >= 0 else -1.0), f"{v:+.1f}%", ha="center",
                  va="bottom" if v >= 0 else "top", fontsize=7, color=COL["ink"])
    ax_d.set_xticks(np.arange(len(pct)))
    ax_d.set_xticklabels(metric_labels)
    ax_d.set_ylabel("Change vs previous full50 (%)")
    ax_d.set_ylim(-10.2, 7.4)
    ax_d.set_title("Full50 is stability evidence", loc="left", fontsize=8, fontweight="bold")
    style_axis(ax_d)

    save_fig(fig, "figS1_acceleration_detail_and_boundary_v2", 10.6, 6.1)


def write_notes(summary_df: pd.DataFrame) -> None:
    best = summary_df[summary_df["profile"] == "prefix_prefill"].set_index("model_size")
    text = f"""# Supplemental ROCm Acceleration Figure Notes

## Figure contract

Core conclusion: ROCm/vLLM serving profiles convert available TP8 hardware capacity into reproducible service-layer acceleration for both 14B and 32B models.

Archetype: quantitative grid with a hero metric row.

Backend: Python/matplotlib only.

Primary evidence: `fig5_rocm_inference_acceleration_v2`.

Supporting evidence: `figS1_acceleration_detail_and_boundary_v2`.

## Claims supported by the data

- 14B service-layer best aggregate output throughput rises from 75.08 to 501.33 tokens/s, a {best.loc['14B','throughput_speedup_vs_baseline']:.2f}x improvement.
- 32B service-layer best aggregate output throughput rises from 36.49 to 254.01 tokens/s, a {best.loc['32B','throughput_speedup_vs_baseline']:.2f}x improvement.
- 14B mean sweep latency decreases from 8.55s to 2.99s.
- 32B mean sweep latency decreases from 17.56s to 5.94s.
- The 14B acceleration-enabled full50 run keeps the same 46/50 pass result, but its wall time is not better than the previous full50 run. Therefore it should be described as quality stability and ROCm-status evidence, not as end-to-end acceleration.

## Reviewer risk

- Do not compare raw 14B and 32B tokens/s as model quality; compare acceleration ratios within each model size.
- Service-layer acceleration and Agent full50 quality are different experimental layers.
- Prefix-cache microbenchmark gain is modest (~1.14x-1.16x warm/unique) and should be framed as evidence of reuse behavior, not the main acceleration source.
"""
    (OUT / "supplement_acceleration_figure_notes.md").write_text(text, encoding="utf-8")

    manifest_path = OUT / "figure_manifest_v2.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        data = {"figures": []}
    existing_ids = {f.get("id") for f in data.get("figures", [])}
    for item in [
        {
            "id": "fig5_rocm_inference_acceleration_v2",
            "claim": "ROCm/vLLM serving profiles provide reproducible 6.7x-7.0x service-layer throughput gains on 14B and 32B.",
            "recommended_section": "Performance optimization / ROCm acceleration",
        },
        {
            "id": "figS1_acceleration_detail_and_boundary_v2",
            "claim": "Concurrency detail and full50 stability bound the acceleration claim: service-layer improves, Agent quality remains stable.",
            "recommended_section": "Supplementary / appendix",
        },
    ]:
        if item["id"] not in existing_ids:
            data.setdefault("figures", []).append(item)
    manifest_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    copy_source_files()
    summary_df, detail_df, prefix_df = collect_data()
    write_clean_tables(summary_df, detail_df, prefix_df)
    figure_5(summary_df, detail_df, prefix_df)
    figure_s1(summary_df, detail_df)
    write_notes(summary_df)


if __name__ == "__main__":
    main()
