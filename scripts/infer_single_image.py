#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from martian_pipeline.config import DEFAULT_CONFIG
from martian_pipeline.detection import detect_swiss_cheese
from martian_pipeline.hirise import parse_hirise_label
from martian_pipeline.io_utils import ensure_dir, load_grayscale_image, normalize_to_uint8, save_image
from martian_pipeline.sfs import compute_area_volume, estimate_depth_map


def _parse_float(value: str | None, fallback: float) -> float:
    if value is None:
        return float(fallback)
    s = str(value).strip()
    if s == "":
        return float(fallback)
    return float(s)


def _component_rows(mask: np.ndarray, depth_map: np.ndarray, pixel_size_m: float, depth_scale: float, min_area_px: int) -> list[dict[str, str]]:
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)

    rows: list[dict[str, str]] = []
    for label in range(1, n_labels):
        area_px = int(stats[label, cv2.CC_STAT_AREA])
        if area_px < min_area_px:
            continue

        comp = (labels == label).astype(np.uint8)
        m = compute_area_volume(comp, depth_map, pixel_size_m, depth_scale=depth_scale)
        cx, cy = centroids[label]

        rows.append(
            {
                "pit_id": "",
                "area_px": str(area_px),
                "centroid_x": f"{cx:.3f}",
                "centroid_y": f"{cy:.3f}",
                "area_m2": f"{m['area_m2']:.6f}",
                "volume_m3": f"{m['volume_m3']:.6f}",
                "mean_depth_m": f"{m['mean_depth_m']:.6f}",
            }
        )

    rows.sort(key=lambda r: float(r["area_m2"]), reverse=True)
    for i, r in enumerate(rows, start=1):
        r["pit_id"] = str(i)
    return rows


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["pit_id", "area_px", "centroid_x", "centroid_y", "area_m2", "volume_m3", "mean_depth_m"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Infer pits, area, and SfS depth/volume from a single Mars image"
    )
    parser.add_argument("--image", required=True, help="Path to grayscale Mars image")
    parser.add_argument("--label", default="", help="Optional HiRISE .LBL metadata file")
    parser.add_argument("--output-dir", default="outputs/inference_single", help="Output directory")

    parser.add_argument("--pixel-size-m", default="", help="Meters per pixel (overrides label)")
    parser.add_argument("--solar-incidence-deg", default="", help="Solar incidence angle in degrees (overrides label)")
    parser.add_argument("--solar-azimuth-deg", default="", help="Solar azimuth angle in degrees (overrides label)")

    parser.add_argument("--gamma", type=float, default=DEFAULT_CONFIG["detection"]["gamma"])
    parser.add_argument("--canny1", type=int, default=DEFAULT_CONFIG["detection"]["canny_threshold1"])
    parser.add_argument("--canny2", type=int, default=DEFAULT_CONFIG["detection"]["canny_threshold2"])
    parser.add_argument("--dilation-kernel", type=int, default=DEFAULT_CONFIG["detection"]["dilation_kernel"])
    parser.add_argument("--erosion-kernel", type=int, default=DEFAULT_CONFIG["detection"]["erosion_kernel"])
    parser.add_argument("--gaussian-kernel", type=int, default=DEFAULT_CONFIG["detection"]["gaussian_kernel"])
    parser.add_argument("--polygon-epsilon-ratio", type=float, default=DEFAULT_CONFIG["detection"]["polygon_epsilon_ratio"])
    parser.add_argument("--min-component-area-px", type=int, default=DEFAULT_CONFIG["detection"]["min_component_area_px"])

    parser.add_argument("--gradient-scale", type=float, default=DEFAULT_CONFIG["sfs"]["gradient_scale"])
    parser.add_argument("--depth-scale", type=float, default=DEFAULT_CONFIG["sfs"]["depth_scale"])

    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")

    label_meta: dict[str, float | str | int | None] = {}
    if args.label:
        label_path = Path(args.label)
        if not label_path.is_absolute():
            label_path = ROOT / label_path
        if label_path.exists():
            label_meta = parse_hirise_label(label_path)

    pixel_size_m = _parse_float(
        args.pixel_size_m if args.pixel_size_m else str(label_meta.get("map_scale_m") or ""),
        fallback=0.25,
    )
    incidence_deg = _parse_float(
        args.solar_incidence_deg if args.solar_incidence_deg else str(label_meta.get("incidence_angle_deg") or ""),
        fallback=66.0,
    )
    azimuth_deg = _parse_float(
        args.solar_azimuth_deg if args.solar_azimuth_deg else str(label_meta.get("sub_solar_azimuth_deg") or ""),
        fallback=180.0,
    )

    detection_params = {
        "gamma": args.gamma,
        "canny_threshold1": args.canny1,
        "canny_threshold2": args.canny2,
        "dilation_kernel": args.dilation_kernel,
        "dilation_iterations": 1,
        "gaussian_kernel": args.gaussian_kernel,
        "erosion_kernel": args.erosion_kernel,
        "erosion_iterations": 1,
        "polygon_epsilon_ratio": args.polygon_epsilon_ratio,
        "min_component_area_px": args.min_component_area_px,
    }
    sfs_params = {
        "gradient_scale": args.gradient_scale,
        "blur_kernel": 5,
        "depth_scale": args.depth_scale,
    }

    image = load_grayscale_image(image_path)
    artifacts = detect_swiss_cheese(image, detection_params)

    sfs = estimate_depth_map(image, incidence_deg, azimuth_deg, sfs_params)
    total = compute_area_volume(artifacts.mask, sfs.depth_map, pixel_size_m, depth_scale=args.depth_scale)

    rows = _component_rows(
        artifacts.mask,
        sfs.depth_map,
        pixel_size_m=pixel_size_m,
        depth_scale=args.depth_scale,
        min_area_px=args.min_component_area_px,
    )

    out_dir = ensure_dir(ROOT / args.output_dir)
    save_image(out_dir / "input_gray.png", image)
    save_image(out_dir / "mask.png", artifacts.mask * 255)
    save_image(out_dir / "overlay.png", artifacts.overlay)
    save_image(out_dir / "final_edges.png", artifacts.final_edges)
    save_image(out_dir / "depth_map_visual.png", normalize_to_uint8(sfs.depth_map))
    _write_csv(out_dir / "pits.csv", rows)

    summary = {
        "image": str(image_path),
        "n_detected_pits": len(rows),
        "pixel_size_m": pixel_size_m,
        "solar_incidence_deg": incidence_deg,
        "solar_azimuth_deg": azimuth_deg,
        "total_area_m2": total["area_m2"],
        "total_volume_m3": total["volume_m3"],
        "mean_depth_m": total["mean_depth_m"],
        "outputs": {
            "mask": str(out_dir / "mask.png"),
            "overlay": str(out_dir / "overlay.png"),
            "depth_map": str(out_dir / "depth_map_visual.png"),
            "pits_csv": str(out_dir / "pits.csv"),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"n_detected_pits={len(rows)}")
    print(f"total_area_m2={total['area_m2']:.6f}")
    print(f"total_volume_m3={total['volume_m3']:.6f}")
    print(f"mean_depth_m={total['mean_depth_m']:.6f}")
    print(f"summary_json={out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
