"""Run task-level parallel benchmark across multiple vLLM endpoints."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_worker_config(path: Path, base_config: str, port: int, model_name: str | None) -> None:
    payload: dict[str, Any] = {
        "extends": base_config.replace("\\", "/"),
        "model": {
            "base_url": f"http://127.0.0.1:{port}/v1",
        },
    }
    if model_name:
        payload["model"]["model_name"] = model_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def merge_csvs(paths: list[Path], output: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    fieldnames: list[str] = []
    for worker_id, path in enumerate(paths):
        for row in read_csv(path):
            row["worker_id"] = str(worker_id)
            rows.append(row)
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    if "worker_id" not in fieldnames:
        fieldnames.append("worker_id")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    return rows


def as_float(value: Any) -> float:
    try:
        return float(value or 0)
    except ValueError:
        return 0.0


def summarize(rows: list[dict[str, str]], wall_time_s: float, workers: int, output_dir: Path) -> dict[str, Any]:
    passed = sum(1 for row in rows if str(row.get("passed", "")).lower() == "true")
    serial_estimate = sum(as_float(row.get("latency_s")) for row in rows)
    output_tokens = sum(as_float(row.get("output_tokens")) for row in rows)
    summary = {
        "schema": "rocm_fpga_8gpu_parallel_summary_v1",
        "workers": workers,
        "tasks": len(rows),
        "passed": passed,
        "pass_rate": passed / max(len(rows), 1),
        "wall_time_s": round(wall_time_s, 4),
        "serial_latency_sum_s": round(serial_estimate, 4),
        "estimated_task_parallel_speedup": round(serial_estimate / wall_time_s, 4) if wall_time_s > 0 else None,
        "aggregate_output_tokens_per_second": round(output_tokens / wall_time_s, 4) if wall_time_s > 0 else None,
    }
    (output_dir / "e2e_8gpu_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# 8 GPU Task-Parallel Benchmark Summary",
        "",
        f"- Workers: {summary['workers']}",
        f"- Tasks: {summary['tasks']}",
        f"- Passed: {summary['passed']}",
        f"- Pass rate: {summary['pass_rate']:.2%}",
        f"- Wall time: {summary['wall_time_s']} s",
        f"- Serial latency sum: {summary['serial_latency_sum_s']} s",
        f"- Estimated task-parallel speedup: {summary['estimated_task_parallel_speedup']}",
        f"- Aggregate output tokens/s: {summary['aggregate_output_tokens_per_second']}",
        "",
    ]
    (output_dir / "e2e_8gpu_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run benchmark shards against multiple local vLLM endpoints.")
    parser.add_argument("--input", default="data/benchmark/fpga_hls_tasks.jsonl")
    parser.add_argument("--base-config", default="configs/rocm_platform.yaml")
    parser.add_argument("--output-dir", default="benchmark/results/8gpu_parallel")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--start-port", type=int, default=8000)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    args = parser.parse_args()

    root = Path.cwd()
    input_path = root / args.input
    output_dir = root / args.output_dir
    shard_dir = output_dir / "shards"
    config_dir = output_dir / "configs"
    log_dir = output_dir / "logs"
    for directory in [shard_dir, config_dir, log_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    tasks = read_jsonl(input_path)
    shards: list[list[dict[str, Any]]] = [[] for _ in range(args.workers)]
    for idx, task in enumerate(tasks):
        shards[idx % args.workers].append(task)

    processes: list[tuple[int, subprocess.Popen[Any], Path]] = []
    outputs: list[Path] = []
    start = time.perf_counter()
    for worker_id, shard in enumerate(shards):
        if not shard:
            continue
        port = args.start_port + worker_id
        shard_path = shard_dir / f"tasks_gpu{worker_id}.jsonl"
        config_path = config_dir / f"rocm_gpu{worker_id}.yaml"
        output_path = output_dir / f"e2e_gpu{worker_id}.csv"
        log_path = log_dir / f"benchmark_gpu{worker_id}.log"
        write_jsonl(shard_path, shard)
        write_worker_config(config_path, args.base_config, port, args.model_name)
        cmd = [
            sys.executable,
            "-m",
            "src.benchmark.run_end2end",
            "--config",
            str(config_path.relative_to(root)),
            "--input",
            str(shard_path.relative_to(root)),
            "--output",
            str(output_path.relative_to(root)),
            "--continue-on-error",
        ]
        log_file = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=root, stdout=log_file, stderr=subprocess.STDOUT)
        log_file.close()
        processes.append((worker_id, proc, log_path))
        outputs.append(output_path)

    exit_codes: dict[str, int] = {}
    for worker_id, proc, log_path in processes:
        exit_codes[f"gpu{worker_id}"] = proc.wait()
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"\n[worker_exit_code] {exit_codes[f'gpu{worker_id}']}\n")

    wall_time_s = time.perf_counter() - start
    merged_path = output_dir / "e2e_8gpu_merged.csv"
    rows = merge_csvs(outputs, merged_path)
    summary = summarize(rows, wall_time_s, args.workers, output_dir)
    summary["worker_exit_codes"] = exit_codes
    (output_dir / "e2e_8gpu_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if any(code != 0 for code in exit_codes.values()):
        raise SystemExit(f"One or more workers failed: {exit_codes}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
