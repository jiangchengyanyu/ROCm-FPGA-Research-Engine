"""YAML configuration loading with environment overrides."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import os
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def resolve_project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _load_yaml_file(path: str | Path) -> dict[str, Any]:
    full_path = resolve_project_path(path)
    if not full_path.exists():
        raise FileNotFoundError(f"Config file not found: {full_path}")
    data = yaml.safe_load(full_path.read_text(encoding="utf-8")) or {}
    parent = data.pop("extends", None)
    if parent:
        return deep_merge(_load_yaml_file(parent), data)
    return data


def _set_nested(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    cur = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def apply_env_overrides(config: dict[str, Any]) -> dict[str, Any]:
    cfg = deepcopy(config)
    mapping = {
        "MODEL_PATH": "model.model_path",
        "MODEL_NAME": "model.model_name",
        "MODEL_BACKEND": "model.backend",
        "LLM_BASE_URL": "model.base_url",
        "ROCR_VISIBLE_DEVICES": "runtime.rocr_visible_devices",
        "HIP_VISIBLE_DEVICES": "runtime.hip_visible_devices",
    }
    for env_key, cfg_key in mapping.items():
        value = os.getenv(env_key)
        if value:
            _set_nested(cfg, cfg_key, value)
    return cfg


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    config_path = path or os.getenv("FPGA_AGENT_CONFIG") or "configs/default.yaml"
    cfg = apply_env_overrides(_load_yaml_file(config_path))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg

