from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import load_config
from .detection import detect_swiss_cheese
from .evaluation import compute_metrics, summarize_metrics
from .height import compute_height_m, load_segments, segment_length_px, summarize_segment_heights
from .hirise import parse_hirise_label
from .io_utils import (
    ensure_dir,
    load_binary_mask,
    load_grayscale_image,
    load_manifest,
    normalize_to_uint8,
    resolve_path,
    save_image,
    write_csv,
)
from .sfs import compute_area_volume, effective_pixel_size_m, estimate_depth_map


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if s == "":
        return None
    return float(s)


def _parse_year(value: Any) -> int | None:
    if value is None:
        return None
    s = str(value).strip()
    if s == "":
        return None
    if len(s) >= 4 and s[:4].isdigit():
        return int(s[:4])
    if s.isdigit() and len(s) == 4:
        return int(s)
    return None


def _component_measurements(
    scene_id: str,
    year: int | None,
    mask: np.ndarray,
    depth_map: np.ndarray,
    pixel_size_m: float,
    depth_scale: float,
    min_component_area_px: int,
    max_features_per_scene: int | None,
) -> list[dict[str, Any]]:
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)

    components: list[dict[str, Any]] = []
    for label in range(1, n_labels):
        area_px = int(stats[label, cv2.CC_STAT_AREA])
        if area_px < min_component_area_px:
            continue
        comp_mask = (labels == label).astype(np.uint8)
        measurements = compute_area_volume(comp_mask, depth_map, pixel_size_m, depth_scale=depth_scale)
        cx, cy = centroids[label]
        components.append(
            {
                "scene_id": scene_id,
                "year": "" if year is None else str(year),
                "area_px": str(area_px),
                "centroid_x": f"{cx:.3f}",
                "centroid_y": f"{cy:.3f}",
                "area_m2": f"{measurements['area_m2']:.6f}",
                "volume_m3": f"{measurements['volume_m3']:.6f}",
                "mean_depth_m": f"{measurements['mean_depth_m']:.6f}",
            }
        )

    components.sort(key=lambda x: float(x["area_m2"]), reverse=True)
    if max_features_per_scene is not None and max_features_per_scene > 0:
        components = components[:max_features_per_scene]
    for i, row in enumerate(components, start=1):
        row["feature_rank"] = str(i)
    return components


def _temporal_comparison(component_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_year: dict[int, list[dict[str, Any]]] = {}
    for row in component_rows:
        y = _parse_year(row.get("year"))
        if y is None:
            continue
        by_year.setdefault(y, []).append(row)

    if len(by_year) < 2:
        return []

    years = sorted(by_year.keys())
    y0, y1 = years[0], years[-1]
    base = sorted(by_year[y0], key=lambda r: float(r["area_m2"]), reverse=True)
    comp = sorted(by_year[y1], key=lambda r: float(r["area_m2"]), reverse=True)

    n = min(len(base), len(comp))
    rows: list[dict[str, Any]] = []
    for i in range(n):
        a0 = float(base[i]["area_m2"])
        v0 = float(base[i]["volume_m3"])
        a1 = float(comp[i]["area_m2"])
        v1 = float(comp[i]["volume_m3"])

        area_diff = a1 - a0
        vol_diff = v1 - v0
        area_pct = (area_diff / a0 * 100.0) if a0 > 0 else 0.0
        vol_pct = (vol_diff / v0 * 100.0) if v0 > 0 else 0.0

        rows.append(
            {
                "feature_rank": str(i + 1),
                "year_start": str(y0),
                "year_end": str(y1),
                "area_start_m2": f"{a0:.6f}",
                "area_end_m2": f"{a1:.6f}",
                "area_diff_m2": f"{area_diff:.6f}",
                "area_increase_pct": f"{area_pct:.6f}",
                "volume_start_m3": f"{v0:.6f}",
                "volume_end_m3": f"{v1:.6f}",
                "volume_diff_m3": f"{vol_diff:.6f}",
                "volume_increase_pct": f"{vol_pct:.6f}",
            }
        )
    return rows


def run_pipeline(config_path: str | Path) -> dict[str, Path]:
    cfg = load_config(config_path)
    root = Path.cwd()

    out_dir = ensure_dir(root / cfg["project"]["output_dir"])
    scene_dir = ensure_dir(out_dir / "scenes")

    manifest_path = resolve_path(cfg["dataset"]["manifest_csv"], root)
    if manifest_path is None or not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    records = load_manifest(manifest_path)
    targets = set(cfg.get("run", {}).get("target_scene_ids", []) or [])
    if targets:
        records = [r for r in records if r.get("scene_id") in targets]

    metric_rows: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []

    for row in records:
        # Optional status flag in manifest for partially downloaded datasets.
        status_flag = str(row.get("status", "")).strip().lower()
        if status_flag and status_flag != "ok":
            continue

        scene_id = row.get("scene_id", "unknown")
        row_out = ensure_dir(scene_dir / scene_id)

        image_path = resolve_path(row.get("image_path"), root)
        if image_path is None or not image_path.exists():
            continue

        image = load_grayscale_image(image_path)
        artifacts = detect_swiss_cheese(image, cfg["detection"])

        save_image(row_out / "mask.png", artifacts.mask * 255)
        save_image(row_out / "overlay.png", artifacts.overlay)

        if cfg.get("run", {}).get("save_intermediate", True):
            save_image(row_out / "01_highlighted.png", artifacts.highlighted)
            save_image(row_out / "02_edges_stage1.png", artifacts.edges_stage1)
            save_image(row_out / "03_filled_stage1.png", artifacts.filled_stage1)
            save_image(row_out / "04_post_morphology.png", artifacts.post_morphology)
            save_image(row_out / "05_edges_stage2.png", artifacts.edges_stage2)
            save_image(row_out / "06_filled_stage2.png", artifacts.filled_stage2)
            save_image(row_out / "07_final_edges.png", artifacts.final_edges)

        gt_path = resolve_path(row.get("ground_truth_path"), root)
        if gt_path and gt_path.exists():
            gt = load_binary_mask(gt_path, shape=image.shape)
            m = compute_metrics(artifacts.mask, gt)
            metric_rows.append(
                {
                    "scene_id": scene_id,
                    "sensor": row.get("sensor", ""),
                    "precision": f"{m['precision']:.6f}",
                    "recall": f"{m['recall']:.6f}",
                    "f1_score": f"{m['f1_score']:.6f}",
                    "quality": f"{m['quality']:.6f}",
                }
            )

        sfs_enabled = bool(cfg.get("sfs", {}).get("enabled", True))
        if not sfs_enabled:
            continue

        label_path = resolve_path(row.get("label_path"), root)
        label_meta: dict[str, Any] = {}
        if label_path and label_path.exists():
            label_meta = parse_hirise_label(label_path)

        map_scale = _parse_float(row.get("pixel_size_m"))
        if map_scale is None:
            map_scale = _parse_float(label_meta.get("map_scale_m"))
        if map_scale is None:
            map_scale = 1.0

        incidence = _parse_float(row.get("solar_incidence_deg"))
        if incidence is None:
            incidence = _parse_float(label_meta.get("incidence_angle_deg"))
        if incidence is None:
            incidence = 66.0

        azimuth = _parse_float(row.get("solar_azimuth_deg"))
        if azimuth is None:
            azimuth = _parse_float(label_meta.get("sub_solar_azimuth_deg"))
        if azimuth is None:
            azimuth = 180.0

        original_h = int(label_meta.get("line_last_pixel") or 0)
        original_w = int(label_meta.get("sample_last_pixel") or 0)
        pixel_size_eff = effective_pixel_size_m(
            map_scale_m_per_px=map_scale,
            original_width=original_w,
            original_height=original_h,
            current_width=image.shape[1],
            current_height=image.shape[0],
        )

        sfs_result = estimate_depth_map(image, incidence, azimuth, cfg["sfs"])
        depth_scale = float(cfg["sfs"].get("depth_scale", 1.0))
        measurements = compute_area_volume(artifacts.mask, sfs_result.depth_map, pixel_size_eff, depth_scale=depth_scale)

        if cfg["sfs"].get("save_depth_maps", True):
            save_image(row_out / "depth_map_visual.png", normalize_to_uint8(sfs_result.depth_map))

        year = _parse_year(row.get("year"))
        if year is None:
            year = _parse_year(label_meta.get("acquisition_time"))

        scene_rows.append(
            {
                "scene_id": scene_id,
                "sensor": row.get("sensor", ""),
                "year": "" if year is None else str(year),
                "pixel_size_m": f"{pixel_size_eff:.6f}",
                "incidence_deg": f"{incidence:.6f}",
                "azimuth_deg": f"{azimuth:.6f}",
                "area_m2": f"{measurements['area_m2']:.6f}",
                "volume_m3": f"{measurements['volume_m3']:.6f}",
                "mean_depth_m": f"{measurements['mean_depth_m']:.6f}",
            }
        )

        min_comp_area = int(cfg["detection"].get("min_component_area_px", 150))
        component_rows.extend(
            _component_measurements(
                scene_id=scene_id,
                year=year,
                mask=artifacts.mask,
                depth_map=sfs_result.depth_map,
                pixel_size_m=pixel_size_eff,
                depth_scale=depth_scale,
                min_component_area_px=min_comp_area,
                max_features_per_scene=int(cfg["sfs"].get("max_features_per_scene", 0)),
            )
        )

    metrics_path = out_dir / "metrics_per_scene.csv"
    write_csv(
        metrics_path,
        metric_rows,
        fieldnames=["scene_id", "sensor", "precision", "recall", "f1_score", "quality"],
    )

    summary_path = out_dir / "metrics_summary.csv"
    write_csv(summary_path, summarize_metrics(metric_rows), fieldnames=["metric", "mean", "std"])

    scene_measurements_path = out_dir / "scene_measurements.csv"
    write_csv(
        scene_measurements_path,
        scene_rows,
        fieldnames=[
            "scene_id",
            "sensor",
            "year",
            "pixel_size_m",
            "incidence_deg",
            "azimuth_deg",
            "area_m2",
            "volume_m3",
            "mean_depth_m",
        ],
    )

    components_path = out_dir / "feature_measurements.csv"
    write_csv(
        components_path,
        component_rows,
        fieldnames=[
            "scene_id",
            "year",
            "area_px",
            "centroid_x",
            "centroid_y",
            "area_m2",
            "volume_m3",
            "mean_depth_m",
            "feature_rank",
        ],
    )

    temporal_path = out_dir / "temporal_comparison.csv"
    write_csv(
        temporal_path,
        _temporal_comparison(component_rows),
        fieldnames=[
            "feature_rank",
            "year_start",
            "year_end",
            "area_start_m2",
            "area_end_m2",
            "area_diff_m2",
            "area_increase_pct",
            "volume_start_m3",
            "volume_end_m3",
            "volume_diff_m3",
            "volume_increase_pct",
        ],
    )

    # Optional height estimation from manually selected segments.
    height_rows: list[dict[str, Any]] = []
    if bool(cfg.get("height", {}).get("enabled", False)):
        segments_csv = resolve_path(cfg["height"].get("segments_csv"), root)
        if segments_csv and segments_csv.exists():
            segment_records = load_segments(segments_csv)
            scene_lookup = {row["scene_id"]: row for row in scene_rows}
            for seg in segment_records:
                scene_id = seg.get("scene_id")
                if not scene_id or scene_id not in scene_lookup:
                    continue

                pixel_size_m = float(scene_lookup[scene_id]["pixel_size_m"])
                incidence_deg = float(scene_lookup[scene_id]["incidence_deg"])
                length_px = segment_length_px(seg)
                height_m = compute_height_m(length_px, pixel_size_m, incidence_deg)

                out = dict(seg)
                out["length_px"] = f"{length_px:.6f}"
                out["height_m"] = f"{height_m:.6f}"
                height_rows.append(out)

        write_csv(out_dir / "height_segments.csv", height_rows)
        write_csv(out_dir / "height_summary.csv", summarize_segment_heights(height_rows))

    return {
        "metrics_per_scene": metrics_path,
        "metrics_summary": summary_path,
        "scene_measurements": scene_measurements_path,
        "feature_measurements": components_path,
        "temporal_comparison": temporal_path,
    }
