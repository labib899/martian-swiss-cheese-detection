from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "project": {"output_dir": "outputs/paper_repro"},
    "dataset": {"manifest_csv": "data/manifest.csv"},
    "detection": {
        "gamma": 1.2,
        "canny_threshold1": 40,
        "canny_threshold2": 120,
        "dilation_kernel": 5,
        "dilation_iterations": 1,
        "gaussian_kernel": 5,
        "erosion_kernel": 3,
        "erosion_iterations": 1,
        "polygon_epsilon_ratio": 0.01,
        "min_component_area_px": 150,
    },
    "sfs": {
        "enabled": True,
        "gradient_scale": 2.0,
        "depth_scale": 1.0,
        "save_depth_maps": True,
        "max_features_per_scene": 3,
    },
    "height": {"enabled": False, "segments_csv": "data/segments/segments.csv"},
    "run": {"save_intermediate": True, "target_scene_ids": []},
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path)
    data = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    if data is None:
        data = {}
    return _deep_merge(DEFAULT_CONFIG, data)
