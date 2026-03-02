#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def _elliptical_mask(shape: tuple[int, int], center: tuple[int, int], axes: tuple[int, int], angle: int) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.ellipse(mask, center, axes, angle, 0, 360, 255, thickness=-1)
    return mask


def _build_scene(rng: np.random.Generator, height: int, width: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    # Base albedo + low-frequency terrain texture.
    base_level = float(rng.uniform(145, 200))
    image = np.full((height, width), base_level, dtype=np.float32)

    low = rng.normal(0, 1, (height, width)).astype(np.float32)
    low = cv2.GaussianBlur(low, (0, 0), sigmaX=rng.uniform(8, 18))
    image += low * rng.uniform(12, 28)

    # Illumination gradient.
    azimuth_deg = float(rng.uniform(0, 360))
    incidence_deg = float(rng.uniform(50, 80))
    az = np.deg2rad(azimuth_deg)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xx = (xx / max(width - 1, 1)) * 2 - 1
    yy = (yy / max(height - 1, 1)) * 2 - 1
    grad = np.cos(az) * xx + np.sin(az) * yy
    image += grad * rng.uniform(12, 32)

    gt = np.zeros((height, width), dtype=np.uint8)

    n_pits = int(rng.integers(4, 12))
    for _ in range(n_pits):
        cx = int(rng.integers(width // 10, width - width // 10))
        cy = int(rng.integers(height // 10, height - height // 10))
        rx = int(rng.integers(max(8, width // 30), max(16, width // 8)))
        ry = int(rng.integers(max(8, height // 30), max(16, height // 8)))
        angle = int(rng.integers(0, 180))

        pit = _elliptical_mask((height, width), (cx, cy), (rx, ry), angle)
        gt = cv2.bitwise_or(gt, pit)

        # Depression interior (dark).
        image[pit > 0] -= rng.uniform(25, 65)

        # Bright rim around pit.
        rim_outer = cv2.dilate(pit, np.ones((3, 3), dtype=np.uint8), iterations=int(rng.integers(1, 3)))
        rim = cv2.subtract(rim_outer, pit)
        image[rim > 0] += rng.uniform(12, 30)

        # Directional shadow cast (dark strip) along solar azimuth.
        shift = int(rng.integers(2, 10))
        dx = int(round(np.cos(az) * shift))
        dy = int(round(np.sin(az) * shift))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        cast = cv2.warpAffine(pit, M, (width, height), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cast = cv2.bitwise_and(cast, cv2.bitwise_not(pit))
        image[cast > 0] -= rng.uniform(10, 30)

    # Sensor noise + slight blur.
    image += rng.normal(0, rng.uniform(2.0, 7.0), image.shape).astype(np.float32)
    if rng.random() < 0.5:
        image = cv2.GaussianBlur(image, (3, 3), sigmaX=0.8)

    image = np.clip(image, 0, 255).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8) * 255
    return image, gt, incidence_deg, azimuth_deg


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Swiss-cheese-like dataset with masks")
    parser.add_argument("--num-images", type=int, default=240)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", default="data/synthetic")
    parser.add_argument("--manifest", default="data/manifest_synthetic.csv")
    parser.add_argument("--prefix", default="SYNTH")
    args = parser.parse_args()

    root = Path.cwd()
    out_root = root / args.output_root
    images_dir = out_root / "images"
    masks_dir = out_root / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    rows: list[dict[str, str]] = []
    for i in range(args.num_images):
        scene_id = f"{args.prefix}_{i+1:04d}"
        img, mask, incidence, azimuth = _build_scene(rng, args.height, args.width)

        img_path = images_dir / f"{scene_id}.png"
        mask_path = masks_dir / f"{scene_id}_mask.png"
        cv2.imwrite(str(img_path), img)
        cv2.imwrite(str(mask_path), mask)

        rows.append(
            {
                "scene_id": scene_id,
                "sensor": "SYNTH",
                "year": "2026",
                "image_path": str(img_path.relative_to(root)),
                "ground_truth_path": str(mask_path.relative_to(root)),
                "label_path": "",
                "pixel_size_m": "0.25",
                "solar_incidence_deg": f"{incidence:.6f}",
                "solar_azimuth_deg": f"{azimuth:.6f}",
                "status": "ok",
                "notes": "synthetic",
            }
        )

    manifest_path = root / args.manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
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
        "status",
        "notes",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"generated_images={args.num_images}")
    print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()
