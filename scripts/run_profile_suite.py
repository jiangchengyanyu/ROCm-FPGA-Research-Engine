"""Run a reproducible ROCm profiling suite for the benchmark pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.benchmark.summarize_csv import summarize_csv
from src.runtime.rocm_env import save_rocm_env


def run_command(cmd: list[str], timeout: int | None = None) -> dict[str, Any]:
    exe = shutil.which(cmd[0])
    if not exe:
        return {
            "cmd": cmd,
            "available": False,
            "usable": False,
            "returncode": None,
            "stdout": "",
            "stderr": f"{cmd[0]} not found",
        }
    try:
        proc = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout)
        combined = f"{proc.stdout}\n{proc.stderr}".lower()
        usable = proc.returncode == 0 and "invalid platform" not in combined and "access is denied" not in combined
        return {
            "cmd": cmd,
            "available": True,
            "usable": usable,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-12000:],
            "stderr": proc.stderr[-6000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "cmd": cmd,
            "available": True,
            "usable": False,
            "returncode": None,
            "stdout": (exc.stdout or "")[-12000:] if isinstance(exc.stdout, str) else "",
            "stderr": f"command timed out after {timeout}s",
        }


def sample_amd_smi(output_csv: Path, stop_event: threading.Event, interval_sec: float) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    amd_smi = shutil.which("amd-smi")
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "available", "returncode", "stdout", "stderr"])
        writer.writeheader()
        while not stop_event.is_set():
            if not amd_smi:
                writer.writerow({
                    "timestamp": time.time(),
                    "available": False,
                    "returncode": "",
                    "stdout": "",
                    "stderr": "amd-smi not found",
                })
                f.flush()
                return
            try:
                proc = subprocess.run([amd_smi, "metric"], capture_output=True, text=True, timeout=20)
                writer.writerow({
                    "timestamp": time.time(),
                    "available": True,
                    "returncode": proc.returncode,
                    "stdout": proc.stdout[-8000:],
                    "stderr": proc.stderr[-2000:],
                })
            except Exception as exc:
                writer.writerow({
                    "timestamp": time.time(),
                    "available": True,
                    "returncode": "",
                    "stdout": "",
                    "stderr": str(exc),
                })
            f.flush()
            stop_event.wait(interval_sec)


def build_benchmark_command(args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "src.benchmark.run_end2end",
        "--config",
        args.config,
        "--input",
        args.input,
        "--output",
        args.output_csv,
        "--continue-on-error",
    ]
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    return cmd


def run_profiled_command(cmd: list[str], profile_dir: Path, use_rocprof: bool) -> dict[str, Any]:
    rocprof = shutil.which("rocprof")
    log_path = profile_dir / "benchmark_command.log"
    if use_rocprof and rocprof:
        rocprof_dir = profile_dir / "rocprof"
        rocprof_dir.mkdir(parents=True, exist_ok=True)
        full_cmd = [rocprof, "-d", str(rocprof_dir), "--hip-trace", "--stats", *cmd]
        mode = "rocprof"
    else:
        full_cmd = cmd
        mode = "plain"
    start = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(full_cmd, stdout=f, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - start
    return {
        "mode": mode,
        "rocprof_available": bool(rocprof),
        "command": full_cmd,
        "returncode": proc.returncode,
        "elapsed_s": round(elapsed, 4),
        "log_path": str(log_path),
    }


def write_stage_breakdown(input_csv: Path, output_csv: Path) -> dict[str, Any]:
    if not input_csv.exists():
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        output_csv.write_text("stage,mean_s,total_s,share\n", encoding="utf-8")
        return {"available": False, "reason": f"{input_csv} not found", "stages": []}

    with input_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    fields = [
        ("retrieval", "retrieval_latency_s"),
        ("generation", "generation_latency_s"),
        ("verification", "verify_latency_s"),
        ("end_to_end", "latency_s"),
    ]
    stage_rows = []
    for stage, field in fields:
        vals = []
        for row in rows:
            try:
                vals.append(float(row.get(field) or 0))
            except ValueError:
                pass
        total = sum(vals)
        mean = total / max(len(vals), 1) if vals else 0.0
        stage_rows.append({"stage": stage, "mean_s": mean, "total_s": total})

    total_e2e = next((item["total_s"] for item in stage_rows if item["stage"] == "end_to_end"), 0.0)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "mean_s", "total_s", "share"])
        writer.writeheader()
        for item in stage_rows:
            share = item["total_s"] / total_e2e if total_e2e > 0 else 0.0
            writer.writerow({
                "stage": item["stage"],
                "mean_s": round(item["mean_s"], 6),
                "total_s": round(item["total_s"], 6),
                "share": round(share, 6),
            })
    return {"available": True, "rows": len(rows), "stages": stage_rows}


def read_file_tail(path: Path, max_chars: int = 4000) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")[-max_chars:]


def write_report(
    profile_dir: Path,
    command_result: dict[str, Any],
    benchmark_summary: dict[str, Any] | None,
    stage_summary: dict[str, Any],
    snapshots: dict[str, Any],
    amd_smi_csv: Path,
) -> None:
    lines = [
        "# ROCm Profiling Bottleneck Report",
        "",
        "## Run Command",
        "",
        f"- Mode: {command_result['mode']}",
        f"- rocprof available: {command_result['rocprof_available']}",
        f"- Return code: {command_result['returncode']}",
        f"- Elapsed: {command_result['elapsed_s']} s",
        f"- Command log: `{command_result['log_path']}`",
        f"- amd-smi samples: `{amd_smi_csv}`",
        "",
        "## Benchmark Summary",
        "",
    ]
    if benchmark_summary:
        avg = benchmark_summary.get("averages", {})
        lines.extend([
            f"- Tasks: {benchmark_summary.get('count')}",
            f"- Passed: {benchmark_summary.get('passed')}",
            f"- Pass rate: {benchmark_summary.get('pass_rate', 0):.2%}",
            f"- Avg latency: {avg.get('latency_s', 0):.4f} s",
            f"- Avg retrieval latency: {avg.get('retrieval_latency_s', 0):.4f} s",
            f"- Avg generation latency: {avg.get('generation_latency_s', 0):.4f} s",
            f"- Avg tokens/s: {avg.get('tokens_per_second', 0):.4f}",
        ])
    else:
        lines.append("- benchmark CSV missing or failed to summarize")

    lines.extend([
        "",
        "## Agent Stage Breakdown",
        "",
        "| Stage | Mean seconds | Total seconds |",
        "|---|---:|---:|",
    ])
    if stage_summary.get("available"):
        for item in stage_summary["stages"]:
            lines.append(f"| {item['stage']} | {item['mean_s']:.6f} | {item['total_s']:.6f} |")
    else:
        lines.append(f"| unavailable | 0 | 0 |")

    lines.extend([
        "",
        "## ROCm Tool Availability",
        "",
        "| Tool | Available | Usable | Return code |",
        "|---|---|---|---:|",
    ])
    for name, item in snapshots.items():
        lines.append(f"| {name} | {item.get('available')} | {item.get('usable')} | {item.get('returncode')} |")

    log_tail = read_file_tail(Path(command_result["log_path"]))
    lines.extend([
        "",
        "## Command Log Tail",
        "",
        "```text",
        log_tail,
        "```",
        "",
        "## Interpretation Guide",
        "",
        "- If generation latency dominates, use vLLM concurrency and multi-GPU task parallelism as the main optimization story.",
        "- If retrieval latency dominates, use GPU-resident reranking or MaxSim optimization as the next-stage innovation story.",
        "- If artifact integrity is incomplete, rerun benchmark before using the result in the paper or PPT.",
    ])
    (profile_dir / "profile_bottleneck_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ROCm profiling suite for ROCm-FPGA Research Engine.")
    parser.add_argument("--config", default="configs/rocm_platform.yaml")
    parser.add_argument("--input", default="data/benchmark/fpga_hls_tasks.jsonl")
    parser.add_argument("--output-csv", default="benchmark/results/profile/e2e_profiled.csv")
    parser.add_argument("--profile-dir", default="benchmark/results/profile")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument("--use-rocprof", action="store_true")
    args = parser.parse_args()

    profile_dir = Path(args.profile_dir)
    profile_dir.mkdir(parents=True, exist_ok=True)
    output_csv = Path(args.output_csv)

    save_rocm_env("benchmark/results/rocm_env.json")
    snapshots = {
        "amd-smi list": run_command(["amd-smi", "list"], timeout=30),
        "amd-smi metric": run_command(["amd-smi", "metric"], timeout=30),
        "rocminfo": run_command(["rocminfo"], timeout=30),
        "rocprof --version": run_command(["rocprof", "--version"], timeout=30),
    }
    (profile_dir / "tool_snapshots.json").write_text(
        json.dumps(snapshots, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    stop_event = threading.Event()
    amd_smi_csv = profile_dir / "amd_smi_samples.csv"
    sampler = threading.Thread(target=sample_amd_smi, args=(amd_smi_csv, stop_event, args.sample_interval), daemon=True)
    sampler.start()
    try:
        command_result = run_profiled_command(build_benchmark_command(args), profile_dir, args.use_rocprof)
    finally:
        stop_event.set()
        sampler.join(timeout=10)

    benchmark_summary = summarize_csv(output_csv) if output_csv.exists() else None
    if benchmark_summary:
        (output_csv.with_suffix(".summary.json")).write_text(
            json.dumps(benchmark_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    stage_summary = write_stage_breakdown(output_csv, profile_dir / "agent_stage_breakdown.csv")
    (profile_dir / "profile_run_summary.json").write_text(
        json.dumps({
            "command_result": command_result,
            "benchmark_summary": benchmark_summary,
            "stage_summary": stage_summary,
            "snapshots_path": str(profile_dir / "tool_snapshots.json"),
            "amd_smi_samples": str(amd_smi_csv),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(profile_dir, command_result, benchmark_summary, stage_summary, snapshots, amd_smi_csv)
    print(f"Wrote {profile_dir / 'profile_bottleneck_report.md'}")
    if command_result["returncode"] != 0:
        raise SystemExit(command_result["returncode"])


if __name__ == "__main__":
    main()
