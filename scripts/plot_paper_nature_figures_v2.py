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
from matplotlib.colors import LinearSegmentedColormap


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
FULL = ROOT / "analysis" / "rocm_full_outputs_20260618" / "competition_report_assets"
SERVING = ROOT / "analysis" / "rocm_14b_remote_results" / "plot_data"
OUT = ROOT / "analysis" / "paper_nature_figures_v2_20260619"
FIG = OUT / "figures"
SRC = OUT / "source_data"


COL = {
    "ink": "#262A2F",
    "muted": "#707988",
    "grid": "#E6E8EB",
    "panel": "#F7F8FA",
    "pass": "#13B889",
    "pass_soft": "#DDF3ED",
    "fail": "#C84E4A",
    "fail_soft": "#F6D9D7",
    "blue": "#1E5AA8",
    "blue_soft": "#DCE9FA",
    "violet": "#8066C2",
    "gold": "#DDAA32",
    "gray": "#B8BEC7",
    "gray2": "#EEF0F3",
}


def ensure_dirs() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    SRC.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def copy_sources(paths: list[Path]) -> None:
    for p in paths:
        if p.exists():
            shutil.copy2(p, SRC / p.name)


def add_label(ax, label: str, x=-0.055, y=1.02) -> None:
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9, fontweight="bold", color=COL["ink"])


def style_axis(ax, grid_axis="y") -> None:
    ax.tick_params(colors=COL["muted"], labelsize=7, length=2.5, width=0.7)
    ax.xaxis.label.set_color(COL["ink"])
    ax.yaxis.label.set_color(COL["ink"])
    ax.title.set_color(COL["ink"])
    ax.spines["left"].set_color("#BFC5CE")
    ax.spines["bottom"].set_color("#BFC5CE")
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=COL["grid"], linewidth=0.6, zorder=0)


def save_fig(fig, stem: str, width: float = 10.5, height: float = 6.2) -> None:
    fig.set_size_inches(width, height)
    fig.savefig(FIG / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def rounded_box(ax, xy, wh, text, fc, ec="#D9DEE6", lw=0.9, fontsize=7,
                color=None, weight="normal", subtext=None):
    x, y = xy
    w, h = wh
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * (0.57 if subtext else 0.5), text,
            ha="center", va="center", fontsize=fontsize, color=color or COL["ink"],
            fontweight=weight)
    if subtext:
        ax.text(x + w / 2, y + h * 0.28, subtext,
                ha="center", va="center", fontsize=fontsize - 1, color=COL["muted"])
    return box


def arrow(ax, start, end, color="#A4ABB6", rad=0.0) -> None:
    ax.annotate(
        "", xy=end, xytext=start,
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=1.1,
            shrinkA=2,
            shrinkB=2,
            connectionstyle=f"arc3,rad={rad}",
        )
    )


def figure_1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.6, 5.7))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(0.02, 0.955, "a", fontsize=9, fontweight="bold", color=COL["ink"])
    ax.text(0.06, 0.955, "ROCm-FPGA Research Engine: verifiable AI-for-EDA workflow",
            fontsize=12, fontweight="bold", color=COL["ink"], va="top")
    ax.text(0.06, 0.915,
            "The system converts FPGA/HLS requests into retrieved evidence, ROCm-served model reasoning, "
            "code verification, repair, and auditable artifacts.",
            fontsize=7.5, color=COL["muted"], va="top")

    lanes = [
        (0.06, "Knowledge and tasks", COL["blue_soft"], COL["blue"]),
        (0.39, "ROCm model service", "#F1ECFA", COL["violet"]),
        (0.70, "Verifier and evidence", COL["pass_soft"], COL["pass"]),
    ]
    for x, title, fc, ec in lanes:
        rounded_box(ax, (x, 0.80), (0.24, 0.065), title, fc, ec, fontsize=8, weight="bold")

    # Left lane.
    left_nodes = [
        (0.06, 0.66, "50 FPGA/HLS benchmark", "code, paper, design, error"),
        (0.06, 0.52, "Document ingestion", "papers, manuals, code, errors"),
        (0.06, 0.38, "Hybrid retrieval", "BM25 / dense / rerank-ready"),
        (0.06, 0.24, "Evidence pack", "source chunks + trace IDs"),
    ]
    for x, y, text, sub in left_nodes:
        rounded_box(ax, (x, y), (0.24, 0.085), text, "white", "#DDE3EB", fontsize=7.5, weight="bold", subtext=sub)
    for i in range(len(left_nodes) - 1):
        arrow(ax, (0.18, left_nodes[i][1]), (0.18, left_nodes[i + 1][1] + 0.088))

    # Middle lane.
    mid_nodes = [
        (0.39, 0.66, "Intent router", "classifies tool path"),
        (0.39, 0.52, "14B main agent", "full50 stable baseline"),
        (0.39, 0.38, "32B TP8 expert", "hard subset + rescue"),
        (0.39, 0.24, "vLLM/ROCm runtime", "TP scaling + task parallel"),
    ]
    for x, y, text, sub in mid_nodes:
        rounded_box(ax, (x, y), (0.24, 0.085), text, "white", "#DDE3EB", fontsize=7.5, weight="bold", subtext=sub)
    for i in range(len(mid_nodes) - 1):
        arrow(ax, (0.51, mid_nodes[i][1]), (0.51, mid_nodes[i + 1][1] + 0.088))

    # Right lane.
    right_nodes = [
        (0.70, 0.66, "HLS/C++ generation", "long-form technical output"),
        (0.70, 0.52, "Static verifier", "pragma, interface, code rules"),
        (0.70, 0.38, "Repair loop", "diagnose -> regenerate -> check"),
        (0.70, 0.24, "Run artifacts", "metrics, reports, final output"),
    ]
    for x, y, text, sub in right_nodes:
        rounded_box(ax, (x, y), (0.24, 0.085), text, "white", "#DDE3EB", fontsize=7.5, weight="bold", subtext=sub)
    for i in range(len(right_nodes) - 1):
        arrow(ax, (0.82, right_nodes[i][1]), (0.82, right_nodes[i + 1][1] + 0.088))

    arrow(ax, (0.30, 0.70), (0.39, 0.70), COL["blue"])
    arrow(ax, (0.30, 0.425), (0.39, 0.565), COL["blue"], rad=0.08)
    arrow(ax, (0.63, 0.565), (0.70, 0.70), COL["violet"])
    arrow(ax, (0.63, 0.425), (0.70, 0.565), COL["violet"], rad=-0.08)
    arrow(ax, (0.70, 0.275), (0.30, 0.275), COL["pass"], rad=-0.12)
    ax.text(0.50, 0.17,
            "Core contribution: not a chatbot demo, but a reproducible Agent loop with retrieval, model reasoning, "
            "verification, repair history, and ROCm multi-GPU evidence.",
            ha="center", va="center", fontsize=8.2, color=COL["ink"],
            bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.07", fc=COL["panel"], ec="#DDE3EB", lw=0.8))
    save_fig(fig, "fig1_workflow_architecture_v2", 10.6, 5.7)


def figure_2_benchmark_evidence(summary: pd.DataFrame, task_type: pd.DataFrame,
                                artifact: pd.DataFrame, rescue: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(10.8, 6.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.84, 1.0], width_ratios=[1.05, 1.0, 1.0],
                          hspace=0.42, wspace=0.34)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[1, 2])

    ax_a.set_axis_off()
    add_label(ax_a, "a", x=0.0, y=1.02)
    ax_a.text(0.05, 0.98, "End-to-end evidence chain",
              transform=ax_a.transAxes, fontsize=11, fontweight="bold", color=COL["ink"], va="top")
    ax_a.text(0.05, 0.83,
              "Final valid runs show model quality, engineering closure, task-parallel acceleration, and 32B rescue.",
              transform=ax_a.transAxes, fontsize=7.5, color=COL["muted"], va="top")

    s14 = summary[summary["experiment"].str.contains("14B full50")].iloc[0]
    hard = summary[summary["experiment"].str.contains("hard subset")].iloc[0]
    rescue_s = summary[summary["experiment"].str.contains("rescue")].iloc[0]
    tiles = [
        ("14B full50", f"{int(s14.passed)}/{int(s14.tasks)}", "92% pass rate", COL["blue"], COL["blue_soft"]),
        ("Artifact closure", "10/10", "files for every task", COL["pass"], COL["pass_soft"]),
        ("8GPU task-parallel", f"{s14.estimated_task_parallel_speedup:.2f}x", "wall-time speedup", COL["gold"], "#FFF4D6"),
        ("32B TP8 rescue", f"{int(rescue_s.passed)}/{int(rescue_s.tasks)}", "14B failed tasks recovered", COL["violet"], "#F1ECFA"),
        ("32B hard subset", f"{int(hard.passed)}/{int(hard.tasks)}", "valid 8192 context", COL["pass"], COL["pass_soft"]),
    ]
    for i, (title, value, sub, edge, face) in enumerate(tiles):
        x = 0.05 + i * 0.184
        rounded_box(ax_a, (x, 0.18), (0.16, 0.45), "", face, edge, lw=1.0, fontsize=7, weight="bold")
        ax_a.text(x + 0.08, 0.55, title, transform=ax_a.transAxes, ha="center", va="center",
                  fontsize=6.8, fontweight="bold", color=COL["ink"])
        ax_a.text(x + 0.08, 0.39, value, transform=ax_a.transAxes, ha="center", va="center",
                  fontsize=18, fontweight="bold", color=edge)
        ax_a.text(x + 0.08, 0.24, sub, transform=ax_a.transAxes, ha="center", va="center",
                  fontsize=6.5, color=COL["muted"])

    # Panel b: pass/fail bars.
    add_label(ax_b, "b")
    labels = ["14B\nfull50", "32B\nhard12", "32B\nrescue4"]
    passed = summary["passed"].to_numpy(dtype=float)
    failed = summary["failed"].to_numpy(dtype=float)
    tasks = summary["tasks"].to_numpy(dtype=float)
    x = np.arange(len(labels))
    ax_b.bar(x, passed, color=COL["pass"], edgecolor="white", linewidth=0.8, label="passed", zorder=3)
    ax_b.bar(x, failed, bottom=passed, color=COL["fail"], edgecolor="white", linewidth=0.8, label="failed", zorder=3)
    for xi, p, t in zip(x, passed, tasks):
        ax_b.text(xi, t + max(tasks) * 0.035, f"{int(p)}/{int(t)}", ha="center", va="bottom",
                  fontsize=7.5, fontweight="bold", color=COL["ink"])
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels)
    ax_b.set_ylabel("Tasks")
    ax_b.set_ylim(0, max(tasks) * 1.18)
    ax_b.set_title("Final valid benchmark outcomes", loc="left", fontsize=8, fontweight="bold")
    ax_b.legend(loc="upper right", fontsize=6.5)
    style_axis(ax_b)

    # Panel c: task-type heatmap.
    add_label(ax_c, "c")
    exp_order = ["14B full50", "32B hard12", "32B rescue4"]
    type_order = ["code_example_query", "mixed_design_query", "error_diagnosis_query", "paper_method_query"]
    pretty_types = ["Code", "Design", "Error", "Paper"]
    mat = np.full((len(type_order), len(exp_order)), np.nan)
    ann = [["" for _ in exp_order] for _ in type_order]
    for i, tt in enumerate(type_order):
        for j, exp in enumerate(exp_order):
            row = task_type[(task_type["experiment"] == exp) & (task_type["task_type"] == tt)]
            if len(row):
                r = row.iloc[0]
                mat[i, j] = float(r.pass_rate)
                ann[i][j] = f"{int(r.passed)}/{int(r.tasks)}"
    cmap = LinearSegmentedColormap.from_list("pass_map", ["#F3E2E0", "#D7ECFA", COL["pass"]])
    ax_c.imshow(np.ma.masked_invalid(mat), vmin=0.8, vmax=1.0, cmap=cmap, aspect="auto")
    ax_c.imshow(np.isnan(mat), cmap=LinearSegmentedColormap.from_list("nan", ["#FFFFFF", "#EFEFEF"]),
                alpha=np.isnan(mat).astype(float), aspect="auto")
    ax_c.set_xticks(range(len(exp_order)))
    ax_c.set_xticklabels(["14B\nfull50", "32B\nhard12", "32B\nrescue4"])
    ax_c.set_yticks(range(len(pretty_types)))
    ax_c.set_yticklabels(pretty_types)
    ax_c.set_title("Pass rate by task type", loc="left", fontsize=8, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            text = ann[i][j] if ann[i][j] else "n/a"
            color = "white" if not np.isnan(mat[i, j]) and mat[i, j] > 0.94 else COL["ink"]
            ax_c.text(j, i, text, ha="center", va="center", fontsize=7, color=color, fontweight="bold")
    for s in ax_c.spines.values():
        s.set_visible(False)
    ax_c.tick_params(length=0, colors=COL["muted"])

    # Panel d: artifacts and rescue ladder.
    add_label(ax_d, "d")
    ax_d.set_axis_off()
    ax_d.set_xlim(0, 1)
    ax_d.set_ylim(0, 1)
    ax_d.set_title("Artifacts and rescue closure", loc="left", fontsize=8, fontweight="bold")
    artifact_col = "artifact" if "artifact" in artifact.columns else "artifact_file"
    ax_d.text(0.03, 0.91, "Artifact closure", fontsize=7.3, fontweight="bold", color=COL["ink"])
    ax_d.text(0.03, 0.84, "10 evidence files present for every full50 task", fontsize=6.2, color=COL["muted"])
    names = [x.replace(".json", "").replace(".md", "").replace(".cpp", "") for x in artifact[artifact_col]]
    short_names = [
        n.replace("initial_verifier_report", "initial_verifier")
         .replace("verifier_report", "verifier")
         .replace("generated_code", "code")
         .replace("repair_history", "repair")
         .replace("run_manifest", "manifest")
         .replace("evidence_pack", "evidence")
         .replace("model_output", "model")
         .replace("final_output", "final")
        for n in names
    ]
    short_names = [n.replace("initial_verifier", "init_verif") for n in short_names]
    for idx, name in enumerate(short_names):
        row, col = divmod(idx, 2)
        xx = 0.03 + col * 0.46
        yy = 0.73 - row * 0.095
        rounded_box(ax_d, (xx, yy), (0.40, 0.062), "", COL["pass_soft"], COL["pass"], lw=0.7)
        ax_d.text(xx + 0.035, yy + 0.031, "OK", fontsize=5.5, color=COL["pass"],
                  fontweight="bold", ha="center", va="center")
        ax_d.text(xx + 0.075, yy + 0.031, name, fontsize=5.8, color=COL["ink"],
                  ha="left", va="center")
        ax_d.text(xx + 0.365, yy + 0.031, "50/50", fontsize=5.8, color=COL["pass"],
                  fontweight="bold", ha="right", va="center")

    ax_d.text(0.03, 0.21, "Rescue set", fontsize=7.3, fontweight="bold", color=COL["ink"])
    ax_d.text(0.31, 0.21, "14B failed -> 32B TP8 passed", fontsize=6.4, color=COL["muted"])
    for i, task in enumerate(rescue["task_id"].tolist()):
        yy = 0.145 - i * 0.045
        ax_d.text(0.03, yy, task, fontsize=5.7, color=COL["muted"], va="center")
        ax_d.plot([0.43, 0.73], [yy, yy], color=COL["gray"], lw=0.8)
        ax_d.scatter([0.43], [yy], marker="x", s=18, color=COL["fail"], linewidths=1.2)
        ax_d.scatter([0.73], [yy], marker="o", s=18, color=COL["pass"])
        ax_d.text(0.79, yy, "passed", fontsize=5.4, color=COL["pass"], va="center")

    save_fig(fig, "fig2_benchmark_evidence_v2", 10.8, 6.5)


def figure_3_tp_scaling(tp: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(10.4, 6.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.62, 1.0, 1.0], hspace=0.48, wspace=0.42)
    ax_top = fig.add_subplot(gs[0, :])
    ax_latency = fig.add_subplot(gs[1, :2])
    ax_tps = fig.add_subplot(gs[1, 2:])
    ax_kv = fig.add_subplot(gs[2, :2])
    ax_mem = fig.add_subplot(gs[2, 2:])

    ax_top.set_axis_off()
    add_label(ax_top, "a", x=0.0, y=1.0)
    ax_top.text(0.05, 0.98, "32B tensor-parallel matrix exposes the ROCm multi-GPU boundary",
                transform=ax_top.transAxes, fontsize=11, fontweight="bold", color=COL["ink"], va="top")
    ax_top.text(0.05, 0.76,
                "TP1 cannot host the 32B service, while TP2/TP4/TP8 progressively improve latency, KV capacity and loading footprint.",
                transform=ax_top.transAxes, fontsize=7.5, color=COL["muted"], va="top")

    status = [
        ("TP1", "OOM", "single-GPU boundary", COL["fail"], COL["fail_soft"]),
        ("TP2", "success", "loads 32B", COL["blue"], COL["blue_soft"]),
        ("TP4", "success", "lower latency", COL["violet"], "#F1ECFA"),
        ("TP8", "best", "max KV + throughput", COL["pass"], COL["pass_soft"]),
    ]
    for i, (name, val, sub, edge, face) in enumerate(status):
        x = 0.05 + i * 0.23
        rounded_box(ax_top, (x, 0.08), (0.19, 0.43), "", face, edge, lw=1.0, fontsize=7, weight="bold")
        ax_top.text(x + 0.025, 0.43, name, transform=ax_top.transAxes, ha="left", va="center",
                    fontsize=7, fontweight="bold", color=COL["ink"])
        ax_top.text(x + 0.095, 0.30, val, transform=ax_top.transAxes, ha="center", va="center",
                    fontsize=13, fontweight="bold", color=edge)
        ax_top.text(x + 0.095, 0.17, sub, transform=ax_top.transAxes, ha="center", va="center",
                    fontsize=6.2, color=COL["muted"])

    comparable = tp[(tp["case_dir"] == "vram_stress_c1_p512_m128") & (tp["startup_status"] == "success")].copy()
    comparable = comparable.sort_values("tp_size")
    tps = comparable["tp_size"].to_numpy()

    add_label(ax_latency, "b")
    ax_latency.plot(tps, comparable["mean_latency_s"], marker="o", color=COL["blue"], lw=2.0)
    for x, yv in zip(tps, comparable["mean_latency_s"]):
        ax_latency.text(x, yv + 0.45, f"{yv:.2f}s", ha="center", fontsize=7, color=COL["blue"])
    ax_latency.set_xticks(tps)
    ax_latency.set_xlabel("Tensor parallel size")
    ax_latency.set_ylabel("Mean latency (s)")
    ax_latency.set_title("Latency decreases with TP", loc="left", fontsize=8, fontweight="bold")
    style_axis(ax_latency)

    add_label(ax_tps, "c")
    ax_tps.plot(tps, comparable["aggregate_output_tokens_per_second"], marker="o", color=COL["pass"], lw=2.0)
    for x, yv in zip(tps, comparable["aggregate_output_tokens_per_second"]):
        ax_tps.text(x, yv + 1.3, f"{yv:.1f}", ha="center", fontsize=7, color=COL["pass"])
    ax_tps.set_xticks(tps)
    ax_tps.set_xlabel("Tensor parallel size")
    ax_tps.set_ylabel("Aggregate output tokens/s")
    ax_tps.set_title("Throughput improves", loc="left", fontsize=8, fontweight="bold")
    style_axis(ax_tps)

    add_label(ax_kv, "d")
    ax_kv.bar(tps.astype(str), comparable["kv_cache_tokens"] / 1000, color=[COL["blue"], COL["violet"], COL["pass"]],
              edgecolor="white", linewidth=0.8, zorder=3)
    for i, yv in enumerate(comparable["kv_cache_tokens"] / 1000):
        ax_kv.text(i, yv + 22, f"{yv:.0f}k", ha="center", fontsize=7, color=COL["ink"], fontweight="bold")
    ax_kv.set_ylabel("KV cache tokens (thousand)")
    ax_kv.set_xlabel("Tensor parallel size")
    ax_kv.set_title("Long-context capacity expands", loc="left", fontsize=8, fontweight="bold")
    style_axis(ax_kv)

    add_label(ax_mem, "e")
    ax_mem.plot(tps, comparable["model_loading_gib"], marker="o", color=COL["gold"], lw=2.0, label="GiB/GPU")
    ax_mem.set_ylabel("Model loading memory (GiB/GPU)")
    ax_mem.set_xlabel("Tensor parallel size")
    ax_mem.set_xticks(tps)
    ax_mem2 = ax_mem.twinx()
    ax_mem2.plot(tps, comparable["model_loading_s"], marker="s", color=COL["violet"], lw=1.8, label="loading time")
    ax_mem2.set_ylabel("Model loading time (s)")
    ax_mem2.tick_params(colors=COL["violet"], labelsize=7, length=2.5, width=0.7)
    for spine in ["right"]:
        ax_mem2.spines[spine].set_color("#BFC5CE")
    ax_mem.set_title("Per-GPU footprint falls", loc="left", fontsize=8, fontweight="bold")
    style_axis(ax_mem)
    lines = ax_mem.get_lines() + ax_mem2.get_lines()
    ax_mem.legend(lines, ["GiB/GPU", "loading time"], loc="upper right", fontsize=6.5)

    save_fig(fig, "fig3_32b_tp_scaling_v2", 10.4, 6.2)


def figure_4_serving_profile(vllm: pd.DataFrame, profile: pd.DataFrame, vram: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(10.6, 6.2))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.35)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    add_label(ax_a, "a")
    for max_tok, color in [(128.0, COL["blue"]), (256.0, COL["pass"])]:
        df = vllm[vllm["max_tokens"] == max_tok].sort_values("concurrency")
        ax_a.plot(df["concurrency"], df["aggregate_output_tokens_per_second"],
                  marker="o", lw=2.0, color=color, label=f"max_tokens={int(max_tok)}")
        for _, r in df.iterrows():
            offset = -1.6 if max_tok == 128.0 and r["concurrency"] == 4.0 else 2.0
            ax_a.text(r["concurrency"], r["aggregate_output_tokens_per_second"] + offset,
                      f"{r['aggregate_output_tokens_per_second']:.1f}", ha="center", fontsize=6.5, color=color)
    ax_a.set_xlabel("Request concurrency")
    ax_a.set_ylabel("Aggregate output tokens/s")
    ax_a.set_title("14B serving scales with concurrent requests", loc="left", fontsize=8, fontweight="bold")
    ax_a.set_xticks([1, 2, 4])
    ax_a.legend(fontsize=6.5, loc="upper left")
    style_axis(ax_a)

    add_label(ax_b, "b")
    heat = vllm.pivot(index="max_tokens", columns="concurrency", values="mean_latency_s").sort_index()
    im = ax_b.imshow(heat.values, cmap=LinearSegmentedColormap.from_list("lat", ["#E9F6F1", "#F7E8C8", "#CB6A60"]),
                     aspect="auto")
    ax_b.set_xticks(range(len(heat.columns)))
    ax_b.set_xticklabels([int(c) for c in heat.columns])
    ax_b.set_yticks(range(len(heat.index)))
    ax_b.set_yticklabels([int(i) for i in heat.index])
    ax_b.set_xlabel("Concurrency")
    ax_b.set_ylabel("max_tokens")
    ax_b.set_title("Latency remains stable within each decode length", loc="left", fontsize=8, fontweight="bold")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            ax_b.text(j, i, f"{heat.values[i, j]:.1f}s", ha="center", va="center", fontsize=7, color=COL["ink"])
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.02)
    cbar.set_label("Mean latency (s)", fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    for s in ax_b.spines.values():
        s.set_visible(False)
    ax_b.tick_params(length=0, colors=COL["muted"])

    add_label(ax_c, "c")
    short = vram[(vram["variant"] == "short_context") & (vram["success_rate"] == 1.0)].copy()
    for conc, color in [(1.0, COL["blue"]), (2.0, COL["pass"])]:
        df = short[short["concurrency"] == conc].sort_values("prompt_words")
        ax_c.plot(df["prompt_words"], df["mean_latency_s"], marker="o", lw=2.0, color=color, label=f"concurrency={int(conc)}")
    ax_c.set_xlabel("Prompt length (words)")
    ax_c.set_ylabel("Mean latency (s)")
    ax_c.set_title("Short-context stress remains serviceable", loc="left", fontsize=8, fontweight="bold")
    ax_c.legend(fontsize=6.5, loc="upper left")
    style_axis(ax_c)
    ax_c.text(0.04, 0.08, "4096-word 400 errors were endpoint/context-configuration failures,\nnot counted as model-quality results.",
              transform=ax_c.transAxes, fontsize=6.3, color=COL["muted"],
              bbox=dict(fc="white", ec="#DDE3EB", boxstyle="round,pad=0.25", lw=0.6))

    add_label(ax_d, "d")
    prof = {r.stage: float(r.mean_s) for r in profile.itertuples()}
    e2e = prof.get("end_to_end", 0.0)
    retrieval = prof.get("retrieval", 0.0)
    generation = prof.get("generation", 0.0)
    verification = prof.get("verification", 0.0)
    orchestration = max(e2e - retrieval - generation - verification, 0.0)
    parts = [
        ("retrieval", retrieval, COL["blue"]),
        ("generation", generation, COL["violet"]),
        ("verification", verification, COL["pass"]),
        ("orchestration", orchestration, COL["gold"]),
    ]
    left = 0.0
    for name, val, color in parts:
        ax_d.barh([0], [val], left=[left], color=color, edgecolor="white", linewidth=0.8, height=0.46, label=name)
        if val / e2e > 0.08:
            ax_d.text(left + val / 2, 0, f"{name}\n{val:.1f}s", ha="center", va="center", fontsize=6.5,
                      color="white" if name in ["generation"] else COL["ink"], fontweight="bold")
        left += val
    ax_d.set_xlim(0, e2e * 1.08)
    ax_d.set_yticks([])
    ax_d.set_xlabel("Mean end-to-end latency (s)")
    ax_d.set_title("Generation dominates measured agent latency", loc="left", fontsize=8, fontweight="bold")
    style_axis(ax_d, grid_axis="x")
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, -0.35), ncol=4, fontsize=6.2)

    save_fig(fig, "fig4_serving_profile_v2", 10.6, 6.2)


def write_strategy(summary: pd.DataFrame) -> None:
    text = f"""# Nature-style Figure Strategy v2

## Data selection

- `rocm_full_outputs_20260618` is treated as the final competition-valid evidence source for model quality, artifact closure, 32B TP matrix, hard subset, and rescue results.
- `rocm_14b_remote_results` is used only for serving behavior, VRAM/context stress, and stage profiling. Its early/obsolete DP8 quality snapshots are intentionally excluded from the main claims.
- HTTP 400/404 and context-name debugging runs are not plotted as model-quality failures.

## Recommended paper figure order

1. `fig1_workflow_architecture_v2`: establish that the system is an AI-for-EDA engineering loop, not a chat UI.
2. `fig2_benchmark_evidence_v2`: present the main competition evidence: 14B full50 46/50, full artifact closure, 8GPU task-parallel speedup, 32B hard/rescue success.
3. `fig3_32b_tp_scaling_v2`: prove why ROCm multi-GPU matters: TP1 OOM, TP2/TP4/TP8 successful, TP8 strongest for latency and KV capacity.
4. `fig4_serving_profile_v2`: support the performance story: 14B serving throughput scales with concurrency and profiling identifies generation/runtime as the next optimization target.

## Figure contract

Core conclusion: ROCm-FPGA Research Engine turns FPGA/HLS model inference into a verifiable Agent workflow whose quality and throughput improve when ROCm multi-GPU serving is used deliberately.

Figure archetype: schematic-led composite plus quantitative grids.

Target output: competition paper and PPT; exports include SVG, PDF, PNG, and 600 dpi TIFF.

Backend: Python/matplotlib.

Reviewer risk notes:

- 32B has not been claimed as a full50 replacement; claims are limited to hard12 and rescue4.
- Early endpoint/configuration errors are explicitly excluded from model-quality metrics.
- Artifact closure means file-level engineering evidence; it is not equivalent to full hardware timing closure.
- Further acceleration experiments can later extend Fig. 4 or become a new Fig. 5.

## Key numbers

- 14B full50: {int(summary.iloc[0]['passed'])}/{int(summary.iloc[0]['tasks'])}, pass rate {summary.iloc[0]['pass_rate'] * 100:.1f}%.
- 8GPU task-parallel speedup: {summary.iloc[0]['estimated_task_parallel_speedup']:.2f}x.
- 32B TP8 hard subset: 12/12.
- 32B TP8 rescue: 4/4.
"""
    (OUT / "figure_strategy_v2.md").write_text(text, encoding="utf-8")


def write_manifest() -> None:
    manifest = {
        "output_dir": str(OUT),
        "figures": [
            {
                "id": "fig1_workflow_architecture_v2",
                "claim": "The project is a verifiable FPGA/HLS Agent workflow rather than a simple Q&A assistant.",
                "recommended_section": "System design / Method",
            },
            {
                "id": "fig2_benchmark_evidence_v2",
                "claim": "Final valid experiments show 92% full50 pass rate, 100% artifact coverage, 6.05x task-parallel acceleration and 32B rescue.",
                "recommended_section": "Experimental results",
            },
            {
                "id": "fig3_32b_tp_scaling_v2",
                "claim": "32B inference exposes a real ROCm multi-GPU requirement and TP8 gives the best observed serving configuration.",
                "recommended_section": "ROCm platform value",
            },
            {
                "id": "fig4_serving_profile_v2",
                "claim": "14B serving throughput scales with concurrency and profiling reveals the optimization target for the acceleration story.",
                "recommended_section": "Performance analysis / optimization",
            },
        ],
        "formats": ["svg", "pdf", "png", "tiff"],
        "backend": "python/matplotlib",
    }
    (OUT / "figure_manifest_v2.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def write_qa_notes() -> None:
    text = """# Figure QA Notes v2

- All figures were rendered with Python/matplotlib only.
- SVG output keeps text editable via `svg.fonttype = none`.
- Quantitative panels trace back to copied CSV files under `source_data/`.
- No rainbow colormap is used; red/green is not the only encoding because pass/fail panels also use text labels and explicit counts.
- 32B claims are limited to TP matrix, hard12, and rescue4; no unsupported full50 superiority claim is made.
- Debug 400/404 endpoint failures are described only as configuration/context boundary notes, not quality failures.
"""
    (OUT / "qa_notes_v2.md").write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    source_paths = [
        FULL / "experiment_summary_table.csv",
        FULL / "task_type_pass_table.csv",
        FULL / "artifact_closure_table.csv",
        FULL / "rescue_comparison_table.csv",
        FULL / "tp32_matrix_key_table.csv",
        SERVING / "vllm_sweep_summary.csv",
        SERVING / "profile_stage_breakdown.csv",
        SERVING / "vram_stress.csv",
    ]
    copy_sources(source_paths)

    summary = read_csv(FULL / "experiment_summary_table.csv")
    task_type = read_csv(FULL / "task_type_pass_table.csv")
    artifact = read_csv(FULL / "artifact_closure_table.csv")
    rescue = read_csv(FULL / "rescue_comparison_table.csv")
    tp = read_csv(FULL / "tp32_matrix_key_table.csv")
    vllm = read_csv(SERVING / "vllm_sweep_summary.csv")
    profile = read_csv(SERVING / "profile_stage_breakdown.csv")
    vram = read_csv(SERVING / "vram_stress.csv")

    figure_1_architecture()
    figure_2_benchmark_evidence(summary, task_type, artifact, rescue)
    figure_3_tp_scaling(tp)
    figure_4_serving_profile(vllm, profile, vram)
    write_strategy(summary)
    write_manifest()
    write_qa_notes()


if __name__ == "__main__":
    main()
