from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class DetectionArtifacts:
    highlighted: np.ndarray
    edges_stage1: np.ndarray
    filled_stage1: np.ndarray
    post_morphology: np.ndarray
    edges_stage2: np.ndarray
    filled_stage2: np.ndarray
    mask: np.ndarray
    final_edges: np.ndarray
    overlay: np.ndarray


def _odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def _adjust_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    gamma = max(1e-6, float(gamma))
    table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, table)


def _contour_fill(binary_edges: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(binary_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    canvas = np.zeros_like(binary_edges)
    cv2.drawContours(canvas, contours, -1, 255, thickness=cv2.FILLED)
    return canvas


def _polygon_close(mask: np.ndarray, epsilon_ratio: float) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    canvas = np.zeros_like(mask)
    for contour in contours:
        peri = cv2.arcLength(contour, True)
        epsilon = max(1.0, float(epsilon_ratio) * peri)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        cv2.drawContours(canvas, [approx], -1, 255, thickness=cv2.FILLED)
    return canvas


def _remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0:
        return mask
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    filtered = np.zeros_like(mask)
    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= min_area:
            filtered[labels == label] = 255
    return filtered


def _overlay_edges(image_gray: np.ndarray, edges: np.ndarray) -> np.ndarray:
    color = cv2.cvtColor(image_gray, cv2.COLOR_GRAY2BGR)
    color[edges > 0] = (255, 0, 0)
    return color


def detect_swiss_cheese(image: np.ndarray, params: dict[str, Any]) -> DetectionArtifacts:
    gamma = float(params.get("gamma", 1.2))
    t1 = int(params.get("canny_threshold1", 40))
    t2 = int(params.get("canny_threshold2", 120))

    dilation_kernel = int(params.get("dilation_kernel", 5))
    dilation_iterations = int(params.get("dilation_iterations", 1))
    erosion_kernel = int(params.get("erosion_kernel", 3))
    erosion_iterations = int(params.get("erosion_iterations", 1))
    gaussian_kernel = _odd(int(params.get("gaussian_kernel", 5)))

    epsilon_ratio = float(params.get("polygon_epsilon_ratio", 0.01))
    min_component_area = int(params.get("min_component_area_px", 150))

    highlighted = _adjust_gamma(image, gamma)
    edges_stage1 = cv2.Canny(highlighted, t1, t2)

    filled_stage1 = _contour_fill(edges_stage1)
    kernel_d = np.ones((max(1, dilation_kernel), max(1, dilation_kernel)), dtype=np.uint8)
    dilated = cv2.dilate(filled_stage1, kernel_d, iterations=max(1, dilation_iterations))

    smoothed = cv2.GaussianBlur(dilated, (gaussian_kernel, gaussian_kernel), 0)
    kernel_e = np.ones((max(1, erosion_kernel), max(1, erosion_kernel)), dtype=np.uint8)
    post_morphology = cv2.erode(smoothed, kernel_e, iterations=max(1, erosion_iterations))

    edges_stage2 = cv2.Canny(post_morphology, t1, t2)
    filled_stage2 = _contour_fill(edges_stage2)

    polygon_mask = _polygon_close(filled_stage2, epsilon_ratio)
    cleaned_mask = _remove_small_components(polygon_mask, min_component_area)

    final_edges = cv2.Canny(cleaned_mask, t1, t2)
    overlay = _overlay_edges(image, final_edges)

    return DetectionArtifacts(
        highlighted=highlighted,
        edges_stage1=edges_stage1,
        filled_stage1=filled_stage1,
        post_morphology=post_morphology,
        edges_stage2=edges_stage2,
        filled_stage2=filled_stage2,
        mask=(cleaned_mask > 0).astype(np.uint8),
        final_edges=final_edges,
        overlay=overlay,
    )
