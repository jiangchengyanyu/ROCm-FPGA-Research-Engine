"""Print and materialize the model-parallel experiment matrix."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def env_or_default(model_cfg: dict[str, Any], key_env: str, key_default: str) -> str:
    env_name = str(model_cfg.get(key_env, ""))
    if env_name and os.getenv(env_name):
        return str(os.getenv(env_name))
    return str(model_cfg.get(key_default, ""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--matrix", default="configs/tp_dp_experiment_matrix.yaml")
    parser.add_argument("--output-md", default="benchmark/results/model_parallel/experiment_matrix.md")
    parser.add_argument("--output-json", default="benchmark/results/model_parallel/experiment_matrix.json")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    matrix = load_yaml(root / args.matrix)
    rows = []
    for tier in ["p0_required", "p1_additions"]:
        for exp in matrix.get(tier, []):
            model_cfg = load_yaml(root / str(exp.get("model_config", "")))
            rows.append(
                {
                    "tier": tier,
                    "name": exp.get("name", ""),
                    "mode": exp.get("mode", ""),
                    "model_key": model_cfg.get("model_key", ""),
                    "model_name": env_or_default(model_cfg, "model_name_env", "default_model_name"),
                    "model_path": env_or_default(model_cfg, "model_path_env", "default_model_path"),
                    "tp_size": exp.get("tp_size", exp.get("tp_sizes", "")),
                    "gpu_list": exp.get("gpu_list", exp.get("gpu_lists", "")),
                    "port": exp.get("port", exp.get("ports", exp.get("start_port", ""))),
                    "goal": exp.get("goal", ""),
                }
            )

    output = {"schema": "materialized_tp_dp_experiment_matrix_v1", "experiments": rows}
    out_json = root / args.output_json
    out_md = root / args.output_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Model Parallel Experiment Matrix",
        "",
        "| Tier | Name | Mode | Model | TP | GPU / Groups | Port(s) | Goal |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['tier']} | {row['name']} | {row['mode']} | {row['model_key']} / `{row['model_name']}` | "
            f"{row['tp_size']} | `{row['gpu_list']}` | `{row['port']}` | {row['goal']} |"
        )
    lines.extend(
        [
            "",
            "## Local/Remote Boundary",
            "",
            "- Local: print this plan, validate Python syntax, package code, and run endpoint-unavailable smoke only.",
            "- Remote ROCm: start vLLM endpoints, run TP/DP/Hybrid experiments, collect metrics and reports.",
        ]
    )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
