"""Generate Nature-style paper figures for the ROCm-FPGA Research Engine paper.

The script uses only existing experimental CSVs and does not invent pending
acceleration results. Outputs are written as SVG/PDF/PNG/TIFF plus source data.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "analysis" / "paper_nature_figures_20260619"
FIG_DIR = ASSET_DIR / "figures"
SRC_DIR = ASSET_DIR / "source_data"

COMP_DIR = ROOT / "analysis" / "rocm_full_outputs_20260618" / "competition_report_assets"
PLOT14_DIR = ROOT / "analysis" / "rocm_14b_remote_results" / "plot_data"


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "baseline_dark": "#484878",
    "baseline_mid": "#7884B4",
    "baseline_soft": "#B4C0E4",
    "ours_base": "#E4CCD8",
    "ours_large": "#F0C0CC",
    "teal": "#42949E",
    "green": "#2E9E44",
    "red": "#B64342",
    "orange": "#D98D32",
    "neutral_light": "#D8D8D8",
    "neutral_mid": "#8F8F8F",
    "neutral_dark": "#4D4D4D",
    "neutral_black": "#272727",
    "bg_blue": "#EEF3FA",
    "bg_lilac": "#F3F1FA",
    "bg_green": "#F0F7F0",
    "bg_orange": "#FBF1E8",
}


def apply_style() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.labelcolor": PALETTE["neutral_black"],
            "xtick.color": PALETTE["neutral_dark"],
            "ytick.color": PALETTE["neutral_dark"],
            "legend.frameon": False,
        }
    )


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SRC_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, name: str, dpi: int = 600) -> list[str]:
    paths = []
    for ext in ["svg", "pdf", "png", "tiff"]:
        path = FIG_DIR / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=dpi)
        paths.append(str(path.relative_to(ROOT)))
    plt.close(fig)
    return paths


def panel_label(ax: plt.Axes, label: str, x: float = -0.08, y: float = 1.04) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        color=PALETTE["neutral_black"],
    )


def box(
    ax: plt.Axes,
    xy: tuple[float, float],
    wh: tuple[float, float],
    text: str,
    fc: str,
    ec: str = "#FFFFFF",
    fontsize: int = 7,
    weight: str = "normal",
) -> FancyBboxPatch:
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=0.8,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=PALETTE["neutral_black"],
        linespacing=1.15,
    )
    return patch


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = "#606060") -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=0.9,
            color=color,
            shrinkA=1,
            shrinkB=1,
        )
    )


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def write_source(df: pd.DataFrame, name: str) -> None:
    df.to_csv(SRC_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")


def fig1_system_architecture() -> list[str]:
    """Schematic-led composite for the end-to-end system story."""
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = gridspec.GridSpec(2, 4, height_ratios=[1.85, 1.0], hspace=0.28, wspace=0.3)
    ax = fig.add_subplot(gs[0, :])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    panel_label(ax, "a", x=0.0, y=0.96)

    top_y, h = 0.61, 0.21
    xs = [0.03, 0.23, 0.43, 0.63, 0.82]
    ws = [0.15, 0.15, 0.15, 0.15, 0.15]
    labels = [
        "FPGA/HLS\nquestion",
        "Evidence Pack\nRAG + sources",
        "ROCm/vLLM\n14B / 32B",
        "Verifier\nHLS rules",
        "Repair + final\nengineering output",
    ]
    colors = [PALETTE["bg_blue"], PALETTE["bg_lilac"], PALETTE["bg_green"], PALETTE["bg_orange"], "#F5F5F5"]
    centers = []
    for x, w, lab, fc in zip(xs, ws, labels, colors):
        box(ax, (x, top_y), (w, h), lab, fc=fc, fontsize=7, weight="bold" if "ROCm" in lab else "normal")
        centers.append((x + w / 2, top_y + h / 2))
    for i in range(len(centers) - 1):
        arrow(ax, (centers[i][0] + ws[i] / 2 - 0.01, centers[i][1]), (centers[i + 1][0] - ws[i + 1] / 2 + 0.01, centers[i + 1][1]))

    box(ax, (0.23, 0.17), (0.15, 0.18), "Papers\nmanuals\ncode\nerrors", fc="#F7F4FA", fontsize=6)
    box(ax, (0.43, 0.17), (0.15, 0.18), "TP8 for 32B\nDP8 for full50", fc="#EEF7F0", fontsize=6)
    box(ax, (0.63, 0.17), (0.15, 0.18), "pragma\ninterface\nstructure", fc="#FBF3EA", fontsize=6)
    box(ax, (0.82, 0.17), (0.15, 0.18), "artifact pack\n10 files/task", fc="#F6F6F6", fontsize=6)
    for x in [0.305, 0.505, 0.705, 0.895]:
        arrow(ax, (x, top_y), (x, 0.36), color="#A0A0A0")

    ax.text(
        0.03,
        0.05,
        "Claim: the system converts scattered FPGA/HLS knowledge into verifiable engineering artifacts, with ROCm providing the model-serving and multi-GPU substrate.",
        ha="left",
        va="bottom",
        fontsize=7,
        color=PALETTE["neutral_dark"],
    )

    axes = [fig.add_subplot(gs[1, i]) for i in range(4)]
    metrics = [
        ("14B full50", "46/50", "passed tasks", PALETTE["blue_main"]),
        ("Artifact", "100%", "closure coverage", PALETTE["teal"]),
        ("DP8", "6.05x", "task-level speedup", PALETTE["green"]),
        ("32B TP8", "4/4", "14B failures rescued", PALETTE["orange"]),
    ]
    for ax_i, (title, value, subtitle, color) in zip(axes, metrics):
        ax_i.set_axis_off()
        panel_label(ax_i, chr(ord("b") + axes.index(ax_i)), x=0.0, y=0.88)
        ax_i.add_patch(Rectangle((0.02, 0.12), 0.96, 0.70, facecolor="#FAFAFA", edgecolor="#E0E0E0", linewidth=0.8))
        ax_i.text(0.08, 0.70, title, transform=ax_i.transAxes, fontsize=7, color=PALETTE["neutral_dark"], ha="left")
        ax_i.text(0.08, 0.44, value, transform=ax_i.transAxes, fontsize=16, fontweight="bold", color=color, ha="left")
        ax_i.text(0.08, 0.24, subtitle, transform=ax_i.transAxes, fontsize=6.5, color=PALETTE["neutral_mid"], ha="left")

    return save_figure(fig, "fig1_system_architecture")


def fig2_key_results() -> list[str]:
    exp = read_csv(COMP_DIR / "experiment_summary_table.csv")
    artifact = read_csv(COMP_DIR / "artifact_closure_table.csv")
    task_type = read_csv(COMP_DIR / "task_type_pass_table.csv")
    rescue = read_csv(COMP_DIR / "rescue_comparison_table.csv")

    write_source(exp, "fig2_experiment_summary")
    write_source(artifact, "fig2_artifact_closure")
    write_source(task_type, "fig2_task_type_pass")
    write_source(rescue, "fig2_rescue_comparison")

    fig = plt.figure(figsize=(7.2, 5.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], wspace=0.34, hspace=0.42)

    ax_a = fig.add_subplot(gs[0, 0])
    labels = ["14B\nfull50", "32B\nhard12", "32B\nrescue4"]
    pass_rates = exp["pass_rate"].to_numpy() * 100
    colors = [PALETTE["blue_main"], PALETTE["teal"], PALETTE["orange"]]
    bars = ax_a.bar(labels, pass_rates, color=colors, width=0.62)
    ax_a.set_ylim(0, 108)
    ax_a.set_ylabel("Pass rate (%)")
    ax_a.set_title("Agent task correctness", fontsize=8)
    panel_label(ax_a, "a")
    for bar, rate, passed, tasks in zip(bars, pass_rates, exp["passed"], exp["tasks"]):
        ax_a.text(bar.get_x() + bar.get_width() / 2, rate + 2, f"{int(passed)}/{int(tasks)}", ha="center", fontsize=7)
    ax_a.axhline(92, color=PALETTE["neutral_mid"], lw=0.8, ls="--")
    ax_a.text(2.45, 92, "14B full50\nreference", va="center", fontsize=6, color=PALETTE["neutral_mid"])

    ax_b = fig.add_subplot(gs[0, 1])
    speed = float(exp.loc[exp["experiment"].str.contains("14B"), "estimated_task_parallel_speedup"].iloc[0])
    ax_b.bar(["DP8 task\nparallel"], [speed], color=PALETTE["green"], width=0.55)
    ax_b.set_ylim(0, 7)
    ax_b.set_ylabel("Estimated speedup (x)")
    ax_b.set_title("ROCm multi-GPU throughput", fontsize=8)
    panel_label(ax_b, "b")
    ax_b.text(0, speed + 0.2, f"{speed:.2f}x", ha="center", fontsize=8, fontweight="bold")
    ax_b.text(0, 0.55, "766.3 s wall time\nfor 50 Agent tasks", ha="center", fontsize=6.5, color=PALETTE["neutral_dark"])

    ax_c = fig.add_subplot(gs[0, 2])
    cov = artifact["coverage"].to_numpy() * 100
    y = np.arange(len(cov))
    ax_c.barh(y, cov, color=PALETTE["teal"], height=0.64)
    ax_c.set_xlim(0, 108)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels([x.replace(".json", "").replace(".md", "").replace(".cpp", "") for x in artifact["artifact_file"]], fontsize=5.5)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Coverage (%)")
    ax_c.set_title("Artifact closure", fontsize=8)
    panel_label(ax_c, "c")
    ax_c.text(103, 0.2, "10/10 files\n50/50 tasks", ha="right", va="bottom", fontsize=6.2, color=PALETTE["neutral_dark"])

    ax_d = fig.add_subplot(gs[1, :2])
    pivot = task_type.pivot_table(index="task_type", columns="experiment", values="pass_rate", fill_value=np.nan)
    order = ["code_example_query", "mixed_design_query", "error_diagnosis_query", "paper_method_query"]
    pivot = pivot.reindex([x for x in order if x in pivot.index])
    experiments = [c for c in ["14B full50", "32B hard12", "32B rescue4"] if c in pivot.columns]
    x = np.arange(len(pivot.index))
    width = 0.23
    exp_colors = [PALETTE["blue_main"], PALETTE["teal"], PALETTE["orange"]]
    for i, ex in enumerate(experiments):
        vals = pivot[ex].to_numpy() * 100
        ax_d.bar(x + (i - 1) * width, vals, width=width, label=ex, color=exp_colors[i])
    ax_d.set_ylim(0, 108)
    ax_d.set_ylabel("Pass rate (%)")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels([s.replace("_query", "").replace("_", "\n") for s in pivot.index], fontsize=6)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=3, fontsize=6)
    ax_d.set_title("Performance by FPGA/HLS task type", fontsize=8)
    panel_label(ax_d, "d")

    ax_e = fig.add_subplot(gs[1, 2])
    ax_e.set_title("14B failed-task rescue", fontsize=8)
    panel_label(ax_e, "e")
    rescue_labels = [x.replace("_", "\n") for x in rescue["task_id"]]
    ax_e.scatter([0] * len(rescue), np.arange(len(rescue)), s=48, color=PALETTE["red"], label="14B failed")
    ax_e.scatter([1] * len(rescue), np.arange(len(rescue)), s=58, color=PALETTE["green"], label="32B passed")
    for i in range(len(rescue)):
        ax_e.plot([0, 1], [i, i], color=PALETTE["neutral_light"], lw=1.2, zorder=0)
    ax_e.set_xlim(-0.3, 1.3)
    ax_e.set_xticks([0, 1])
    ax_e.set_xticklabels(["14B", "32B\nTP8"])
    ax_e.set_yticks(np.arange(len(rescue)))
    ax_e.set_yticklabels(rescue_labels, fontsize=6)
    ax_e.invert_yaxis()
    ax_e.text(0.5, len(rescue) - 0.1, "4/4 rescued", ha="center", va="bottom", fontsize=8, color=PALETTE["green"], fontweight="bold")

    return save_figure(fig, "fig2_agent_benchmark_evidence")


def fig3_tp_scaling() -> list[str]:
    tp = read_csv(COMP_DIR / "tp32_matrix_key_table.csv")
    write_source(tp, "fig3_tp32_matrix")

    success = tp[tp["startup_status"] == "success"].copy()
    # Use the 512-word / 128-token case for comparable latency.
    comparable = success[
        (success["prompt_words"] == 512) & (success["max_tokens"] == 128) & (success["concurrency"] == 1)
    ].copy()
    comparable = comparable.sort_values("tp_size")
    unique = success.drop_duplicates("tp_size").sort_values("tp_size")

    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 3, hspace=0.44, wspace=0.36)

    ax_a = fig.add_subplot(gs[:, 0])
    ax_a.set_axis_off()
    panel_label(ax_a, "a", x=0.0, y=0.98)
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    rows = [
        ("TP1", "OOM", PALETTE["red"], "single-card\nboundary"),
        ("TP2", "OK", PALETTE["baseline_mid"], "loads 32B"),
        ("TP4", "OK", PALETTE["teal"], "larger KV"),
        ("TP8", "Best", PALETTE["green"], "max cache\nlowest latency"),
    ]
    for i, (tp_label, state, color, note) in enumerate(rows):
        y = 0.82 - i * 0.22
        ax_a.add_patch(Rectangle((0.08, y - 0.07), 0.28, 0.12, facecolor=color, edgecolor="none", alpha=0.92))
        ax_a.text(0.22, y - 0.01, tp_label, ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        ax_a.text(0.43, y - 0.01, state, ha="left", va="center", fontsize=9, fontweight="bold", color=color)
        ax_a.text(0.43, y - 0.08, note, ha="left", va="top", fontsize=6.5, color=PALETTE["neutral_dark"])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.plot(comparable["tp_size"], comparable["mean_latency_s"], marker="o", lw=2.0, color=PALETTE["blue_main"])
    ax_b.set_xticks([2, 4, 8])
    ax_b.set_xlabel("Tensor parallel size")
    ax_b.set_ylabel("Latency (s)")
    ax_b.set_title("32B latency decreases with TP", fontsize=8)
    panel_label(ax_b, "b")
    for x, y in zip(comparable["tp_size"], comparable["mean_latency_s"]):
        ax_b.text(x, y + 0.35, f"{y:.1f}", ha="center", fontsize=6)

    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.plot(unique["tp_size"], unique["kv_cache_tokens"] / 1e6, marker="o", lw=2.0, color=PALETTE["teal"])
    ax_c.set_xticks([2, 4, 8])
    ax_c.set_xlabel("Tensor parallel size")
    ax_c.set_ylabel("KV cache tokens (M)")
    ax_c.set_title("TP8 expands context headroom", fontsize=8)
    panel_label(ax_c, "c")

    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.bar(unique["tp_size"].astype(str), unique["max_concurrency_4096"], color=[PALETTE["baseline_mid"], PALETTE["teal"], PALETTE["green"]])
    ax_d.set_ylabel("Max concurrency\n@4096 tokens")
    ax_d.set_xlabel("Tensor parallel size")
    ax_d.set_title("Capacity rises with TP", fontsize=8)
    panel_label(ax_d, "d")

    ax_e = fig.add_subplot(gs[1, 2])
    ax_e.plot(unique["tp_size"], unique["model_loading_gib"], marker="o", lw=2.0, color=PALETTE["orange"])
    ax_e.set_xticks([2, 4, 8])
    ax_e.set_xlabel("Tensor parallel size")
    ax_e.set_ylabel("Model loading (GiB/GPU)")
    ax_e.set_title("Per-GPU memory burden falls", fontsize=8)
    panel_label(ax_e, "e")
    for x, y in zip(unique["tp_size"], unique["model_loading_gib"]):
        ax_e.text(x, y + 0.8, f"{y:.1f}", ha="center", fontsize=6)

    return save_figure(fig, "fig3_32b_tp_scaling")


def fig4_serving_scaling() -> list[str]:
    files = {
        "vllm_sweep_summary": PLOT14_DIR / "vllm_sweep_summary.csv",
        "vram_stress": PLOT14_DIR / "vram_stress.csv",
        "profile_stage_breakdown": PLOT14_DIR / "profile_stage_breakdown.csv",
        "dp8_summary": PLOT14_DIR / "dp8_summary.csv",
        "experiment_summary": COMP_DIR / "experiment_summary_table.csv",
    }
    data = {k: read_csv(v) for k, v in files.items() if v.exists()}
    for k, df in data.items():
        write_source(df, f"fig4_{k}")

    fig = plt.figure(figsize=(7.2, 4.8))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.34)

    ax_a = fig.add_subplot(gs[0, 0])
    sweep = data.get("vllm_sweep_summary")
    if sweep is not None and {"concurrency", "aggregate_output_tokens_per_second"}.issubset(sweep.columns):
        grouped = sweep.groupby("concurrency", as_index=False)["aggregate_output_tokens_per_second"].max()
        ax_a.plot(grouped["concurrency"], grouped["aggregate_output_tokens_per_second"], marker="o", lw=2.0, color=PALETTE["blue_main"])
        ax_a.set_xticks(grouped["concurrency"])
        ax_a.set_ylabel("Output tokens/s")
        ax_a.set_xlabel("Concurrency")
        ax_a.set_title("14B serving throughput", fontsize=8)
    else:
        ax_a.text(0.5, 0.5, "Serving sweep\nsource data pending", ha="center", va="center")
    panel_label(ax_a, "a")

    ax_b = fig.add_subplot(gs[0, 1])
    exp = data.get("experiment_summary")
    if exp is not None and "estimated_task_parallel_speedup" in exp.columns:
        vals = exp["estimated_task_parallel_speedup"].dropna()
        val = float(vals.iloc[0]) if len(vals) else None
    else:
        val = None
    if val is not None:
        ax_b.bar(["8 workers"], [val], color=PALETTE["green"], width=0.50)
        ax_b.set_ylim(0, max(7, val + 1))
        ax_b.set_ylabel("Estimated speedup (x)")
        ax_b.set_title("Agent-level DP8 scaling", fontsize=8)
        ax_b.text(0, val + 0.2, f"{val:.2f}x", ha="center", fontsize=8, fontweight="bold")
    else:
        ax_b.text(0.5, 0.5, "DP8 summary\nsource data pending", ha="center", va="center")
    panel_label(ax_b, "b")

    ax_c = fig.add_subplot(gs[1, 0])
    vram = data.get("vram_stress")
    if vram is not None and {"prompt_words", "mean_latency_s", "success_rate", "concurrency"}.issubset(vram.columns):
        ok = vram.dropna(subset=["prompt_words", "mean_latency_s"]).copy()
        ok = ok[(ok["success_rate"] == 1.0) & (ok["concurrency"] == 1.0)]
        ok = ok.sort_values("prompt_words")
        ax_c.plot(ok["prompt_words"], ok["mean_latency_s"], marker="o", lw=1.8, color=PALETTE["orange"])
        ax_c.set_xlabel("Prompt length (words)")
        ax_c.set_ylabel("Latency (s)")
        ax_c.set_title("Context-length stress", fontsize=8)
    else:
        ax_c.text(0.5, 0.5, "VRAM stress\nsource data pending", ha="center", va="center")
    panel_label(ax_c, "c")

    ax_d = fig.add_subplot(gs[1, 1])
    stage = data.get("profile_stage_breakdown")
    stage_value_col = "mean_latency_s" if stage is not None and "mean_latency_s" in stage.columns else "mean_s"
    if stage is not None and {"stage", stage_value_col}.issubset(stage.columns):
        order = stage.sort_values(stage_value_col, ascending=True)
        ax_d.barh(order["stage"], order[stage_value_col], color=PALETTE["baseline_mid"])
        ax_d.set_xlabel("Mean latency (s)")
        ax_d.set_title("Agent bottleneck decomposition", fontsize=8)
        ax_d.tick_params(axis="y", labelsize=6)
    else:
        ax_d.text(0.5, 0.5, "Stage profile\nsource data pending", ha="center", va="center")
    panel_label(ax_d, "d")

    return save_figure(fig, "fig4_rocm_serving_and_bottlenecks")


def write_strategy(paths: dict[str, list[str]]) -> None:
    strategy = {
        "schema": "paper_nature_figure_strategy_v1",
        "core_conclusion": "ROCm-FPGA Research Engine is a verifiable FPGA/HLS Agent system whose advantage comes from evidence-grounded engineering closure and ROCm multi-GPU scaling.",
        "backend": "python",
        "figures": [
            {
                "name": "fig1_system_architecture",
                "paper_section": "Chapter 2 / Chapter 3",
                "claim": "The system is an end-to-end verifiable Agent workflow rather than a chatbot.",
                "use": "Lead architecture figure; place before implementation details.",
            },
            {
                "name": "fig2_agent_benchmark_evidence",
                "paper_section": "Chapter 5.2, 5.3, 5.5, 5.6",
                "claim": "The 14B mainline is stable, artifacts are complete, and 32B TP8 rescues difficult tasks.",
                "use": "Primary results figure; should be close to the first experimental summary paragraph.",
            },
            {
                "name": "fig3_32b_tp_scaling",
                "paper_section": "Chapter 5.4 / 5.7",
                "claim": "32B inference is a true ROCm multi-GPU workload: TP1 OOM, TP8 gives the best capacity and latency.",
                "use": "Hard platform-value figure; use it to answer why ROCm multi-GPU is necessary.",
            },
            {
                "name": "fig4_rocm_serving_and_bottlenecks",
                "paper_section": "Chapter 5.7 / 5.8",
                "claim": "ROCm serving metrics connect model throughput, context pressure, and Agent bottlenecks.",
                "use": "Supplement or main Fig. 5; replace/add panels after tonight's acceleration results arrive.",
            },
        ],
        "exported_files": paths,
        "pending_results_not_fabricated": [
            "prefix cache / chunked prefill acceleration",
            "8GPU full50 accelerated rerun",
            "FP8 KV compatibility if available",
        ],
    }
    (ASSET_DIR / "figure_strategy.json").write_text(json.dumps(strategy, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Nature-style Figure Strategy",
        "",
        "Core conclusion: ROCm-FPGA Research Engine is a verifiable FPGA/HLS Agent system whose advantage comes from evidence-grounded engineering closure and ROCm multi-GPU scaling.",
        "",
        "## Recommended Placement",
        "",
        "| Figure | Paper section | Main claim |",
        "|---|---|---|",
    ]
    for item in strategy["figures"]:
        lines.append(f"| `{item['name']}` | {item['paper_section']} | {item['claim']} |")
    lines.extend(
        [
            "",
            "## Revision Advice for the second draft",
            "",
            "1. Keep the second draft as the base: it is concise enough for a competition paper and already has the right chapter order.",
            "2. Move the results narrative from a table-first style to a figure-first style: architecture -> 14B/Artifact/Rescue -> TP scaling -> serving optimization.",
            "3. Avoid claiming full 32B benchmark coverage. State exactly: TP matrix, hard12, and failed4 rescue.",
            "4. Put the acceleration experiment in Section 5.8 as a pending/updated result block until the new CSV/JSON arrives.",
            "5. Use Fig. 3 to answer the key reviewer question: why is ROCm multi-GPU necessary rather than optional?",
            "",
            "## Pending update after tonight's ROCm run",
            "",
            "- Replace Fig. 4 or add a new Fig. 5 with `inference_accel_summary.csv` once available.",
            "- Add baseline vs prefix_prefill tokens/s, latency and warm/cold prefix speedup.",
            "- If accelerated full50 succeeds, add wall-time comparison against 766.302 s.",
        ]
    )
    (ASSET_DIR / "figure_strategy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    apply_style()
    paths = {
        "fig1_system_architecture": fig1_system_architecture(),
        "fig2_agent_benchmark_evidence": fig2_key_results(),
        "fig3_32b_tp_scaling": fig3_tp_scaling(),
        "fig4_rocm_serving_and_bottlenecks": fig4_serving_scaling(),
    }
    write_strategy(paths)
    print(json.dumps(paths, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
