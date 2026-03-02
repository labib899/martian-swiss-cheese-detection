#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from martian_pipeline.hirise import build_hirise_urls, download_file, parse_hirise_label


def _load_existing_manifest(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "scene_id",
        "sensor",
        "year",
        "image_path",
        "ground_truth_path",
        "label_path",
        "pixel_size_m",
        "solar_incidence_deg",
        "solar_azimuth_deg",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download HiRISE scenes and build/update manifest")
    parser.add_argument(
        "--scenes",
        default="PSP_004000_0945,ESP_020746_0945",
        help="Comma-separated scene IDs",
    )
    parser.add_argument(
        "--variant",
        choices=["browse_jpg", "quicklook_jp2", "full_jp2"],
        default="browse_jpg",
        help="Image variant to download",
    )
    parser.add_argument(
        "--output-root",
        default="data/raw/hirise",
        help="Output directory for downloaded scenes",
    )
    parser.add_argument(
        "--manifest",
        default="data/manifest.csv",
        help="Manifest CSV path to create/update",
    )
    args = parser.parse_args()

    scene_ids = [s.strip() for s in args.scenes.split(",") if s.strip()]
    output_root = ROOT / args.output_root
    manifest_path = ROOT / args.manifest

    existing_rows = _load_existing_manifest(manifest_path)
    existing_by_scene = {row.get("scene_id", ""): row for row in existing_rows}

    for scene_id in scene_ids:
        urls = build_hirise_urls(scene_id)
        scene_dir = output_root / scene_id
        scene_dir.mkdir(parents=True, exist_ok=True)

        image_ext = ".jpg" if args.variant == "browse_jpg" else ".jp2"
        image_path = scene_dir / f"{scene_id}_RED{image_ext}"
        label_path = scene_dir / f"{scene_id}_RED.LBL"

        print(f"Downloading {scene_id} ({args.variant})...")
        download_file(urls[args.variant], image_path)
        download_file(urls["label"], label_path)

        meta = parse_hirise_label(label_path)
        year = ""
        acq = meta.get("acquisition_time")
        if isinstance(acq, str) and len(acq) >= 4 and acq[:4].isdigit():
            year = acq[:4]

        row = {
            "scene_id": scene_id,
            "sensor": "HiRISE",
            "year": year,
            "image_path": str(image_path.relative_to(ROOT)),
            "ground_truth_path": "",
            "label_path": str(label_path.relative_to(ROOT)),
            "pixel_size_m": "" if meta.get("map_scale_m") is None else str(meta["map_scale_m"]),
            "solar_incidence_deg": "" if meta.get("incidence_angle_deg") is None else str(meta["incidence_angle_deg"]),
            "solar_azimuth_deg": "" if meta.get("sub_solar_azimuth_deg") is None else str(meta["sub_solar_azimuth_deg"]),
        }
        existing_by_scene[scene_id] = row

    merged_rows = [existing_by_scene[k] for k in sorted(existing_by_scene.keys()) if k]
    _write_manifest(manifest_path, merged_rows)
    print(f"Updated manifest: {manifest_path}")


if __name__ == "__main__":
    main()
