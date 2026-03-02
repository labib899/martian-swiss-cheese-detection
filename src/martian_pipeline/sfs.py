from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class SfSResult:
    depth_map: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    nz: np.ndarray


def light_direction(incidence_deg: float, azimuth_deg: float) -> np.ndarray:
    inc = np.deg2rad(float(incidence_deg))
    az = np.deg2rad(float(azimuth_deg))

    dx = np.sin(inc) * np.sin(az)
    dy = np.sin(inc) * np.cos(az)
    dz = np.cos(inc)

    d = np.array([dx, dy, dz], dtype=np.float64)
    norm = np.linalg.norm(d)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return d / norm


def _frankot_chellappa(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    rows, cols = p.shape

    wx = np.tile(2.0 * np.pi * np.fft.fftfreq(cols), (rows, 1))
    wy = np.tile(2.0 * np.pi * np.fft.fftfreq(rows), (cols, 1)).T

    p_hat = np.fft.fft2(p)
    q_hat = np.fft.fft2(q)

    denom = wx**2 + wy**2
    denom[0, 0] = 1.0

    z_hat = (-1j * wx * p_hat - 1j * wy * q_hat) / denom
    z_hat[0, 0] = 0.0

    z = np.real(np.fft.ifft2(z_hat))
    return z


def estimate_depth_map(
    image: np.ndarray,
    incidence_deg: float,
    azimuth_deg: float,
    params: dict[str, Any] | None = None,
) -> SfSResult:
    params = params or {}
    gradient_scale = float(params.get("gradient_scale", 2.0))
    blur_kernel = int(params.get("blur_kernel", 5))
    if blur_kernel % 2 == 0:
        blur_kernel += 1

    image_f = image.astype(np.float32) / 255.0
    if blur_kernel >= 3:
        image_f = cv2.GaussianBlur(image_f, (blur_kernel, blur_kernel), 0)

    ix = cv2.Sobel(image_f, cv2.CV_64F, 1, 0, ksize=3)
    iy = cv2.Sobel(image_f, cv2.CV_64F, 0, 1, ksize=3)

    d = light_direction(incidence_deg, azimuth_deg)
    dx, dy, _ = d

    px = -gradient_scale * ix / (abs(dx) + 1e-3)
    py = -gradient_scale * iy / (abs(dy) + 1e-3)

    norm = np.sqrt(px**2 + py**2 + 1.0)
    nx = -px / norm
    ny = -py / norm
    nz = 1.0 / norm

    p = -nx / (nz + 1e-8)
    q = -ny / (nz + 1e-8)
    depth = _frankot_chellappa(p, q)

    return SfSResult(depth_map=depth, nx=nx, ny=ny, nz=nz)


def compute_area_volume(
    mask: np.ndarray,
    depth_map: np.ndarray,
    pixel_size_m: float,
    depth_scale: float = 1.0,
) -> dict[str, float]:
    mask_bool = mask > 0
    n_pixels = int(mask_bool.sum())
    if n_pixels == 0:
        return {
            "area_m2": 0.0,
            "volume_m3": 0.0,
            "mean_depth_m": 0.0,
            "n_pixels": 0.0,
        }

    depth_px = depth_map.astype(np.float64)
    inside = depth_px[mask_bool]
    rel = inside - inside.min()
    rel = np.maximum(rel, 0.0)

    area = n_pixels * (pixel_size_m**2)
    volume = rel.sum() * (pixel_size_m**3) * depth_scale
    mean_depth = rel.mean() * pixel_size_m * depth_scale

    return {
        "area_m2": float(area),
        "volume_m3": float(volume),
        "mean_depth_m": float(mean_depth),
        "n_pixels": float(n_pixels),
    }


def effective_pixel_size_m(
    map_scale_m_per_px: float,
    original_width: int,
    original_height: int,
    current_width: int,
    current_height: int,
) -> float:
    if current_width <= 0 or current_height <= 0:
        return map_scale_m_per_px

    sx = original_width / current_width if original_width > 0 else 1.0
    sy = original_height / current_height if original_height > 0 else 1.0
    scale_ratio = (sx + sy) / 2.0
    return float(map_scale_m_per_px * scale_ratio)
