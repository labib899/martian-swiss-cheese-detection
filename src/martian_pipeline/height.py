from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np


def load_segments(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()})
    return rows


def segment_length_px(segment: dict[str, Any]) -> float:
    x1 = float(segment["x1"])
    y1 = float(segment["y1"])
    x2 = float(segment["x2"])
    y2 = float(segment["y2"])
    return float(np.hypot(x2 - x1, y2 - y1))


def compute_height_m(length_px: float, pixel_size_m: float, incidence_deg: float) -> float:
    return float(length_px * pixel_size_m * np.tan(np.deg2rad(incidence_deg)))


def summarize_segment_heights(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    if not rows:
        return []

    summary: list[dict[str, str]] = []
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_scene.setdefault(row["scene_id"], []).append(row)

    for scene_id, values in by_scene.items():
        shadow = np.array([float(v["height_m"]) for v in values if v.get("segment_type", "").lower() == "shadow"])
        illum = np.array([float(v["height_m"]) for v in values if v.get("segment_type", "").lower() == "illuminated"])

        shadow_avg = float(shadow.mean()) if shadow.size else 0.0
        illum_avg = float(illum.mean()) if illum.size else 0.0

        summary.append(
            {
                "scene_id": scene_id,
                "shadow_avg_m": f"{shadow_avg:.6f}",
                "illuminated_avg_m": f"{illum_avg:.6f}",
                "delta_h_m": f"{(shadow_avg - illum_avg):.6f}",
                "overall_avg_m": f"{((shadow_avg + illum_avg) / 2.0):.6f}",
            }
        )

    return summary
