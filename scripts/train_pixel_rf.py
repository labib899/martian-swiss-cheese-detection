#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def resolve(root: Path, p: str) -> Path:
    x = Path(p)
    return x if x.is_absolute() else (root / x)


def features_from_image(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32) / 255.0
    sobelx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)

    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = xx / max(w - 1, 1)
    yy = yy / max(h - 1, 1)

    feats = np.stack([g, sobelx, sobely, lap, xx, yy], axis=-1)
    return feats.reshape(-1, feats.shape[-1])


def mask_to_labels(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).astype(np.uint8).reshape(-1)


def sample_pixels(X: np.ndarray, y: np.ndarray, per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    out_x = []
    out_y = []
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        if idx.size == 0:
            continue
        take = min(per_class, idx.size)
        chosen = rng.choice(idx, size=take, replace=False)
        out_x.append(X[chosen])
        out_y.append(y[chosen])
    if not out_x:
        return np.empty((0, X.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.uint8)
    return np.vstack(out_x), np.concatenate(out_y)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def split_rows(rows: list[dict[str, str]], seed: int) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(rows))
    rng.shuffle(idx)
    n = len(rows)
    n_train = max(1, int(0.7 * n))
    n_val = max(1, int(0.15 * n)) if n >= 3 else 1
    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]
    if test_idx.size == 0 and n > 2:
        test_idx = idx[-1:]
        val_idx = idx[n_train : -1]
    return [rows[i] for i in train_idx], [rows[i] for i in val_idx], [rows[i] for i in test_idx]


def collect_dataset(rows: Iterable[dict[str, str]], root: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    out = []
    for r in rows:
        scene = r["scene_id"]
        ip = resolve(root, r["image_path"])
        gp = resolve(root, r["ground_truth_path"])
        img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
        if img is None or gt is None:
            continue
        if gt.shape != img.shape:
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        out.append((scene, img, gt))
    return out


def evaluate_split(model: RandomForestClassifier, split: list[tuple[str, np.ndarray, np.ndarray]]) -> dict[str, float]:
    if not split:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    ys_true = []
    ys_pred = []
    for _, img, gt in split:
        X = features_from_image(img)
        pred = model.predict(X)
        ys_true.append(mask_to_labels(gt))
        ys_pred.append(pred)
    y_true = np.concatenate(ys_true)
    y_pred = np.concatenate(ys_pred)
    return metrics(y_true, y_pred)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a supervised pixel-wise RandomForest baseline")
    parser.add_argument("--manifest", default="data/manifest_paper22.csv")
    parser.add_argument("--model-out", default="outputs/models/rf_pixel.joblib")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-class", type=int, default=60000)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=24)
    args = parser.parse_args()

    root = Path.cwd()
    rows = read_manifest(root / args.manifest)

    # Keep only rows with local GT masks.
    labeled = []
    for r in rows:
        if str(r.get("status", "")).strip().lower() not in {"", "ok"}:
            continue
        gt = r.get("ground_truth_path", "").strip()
        if not gt:
            continue
        gp = resolve(root, gt)
        ip = resolve(root, r.get("image_path", ""))
        if gp.exists() and ip.exists():
            labeled.append(r)

    if len(labeled) < 3:
        raise SystemExit(
            "Need at least 3 labeled scenes (image_path + ground_truth_path) for train/val/test. "
            f"Found {len(labeled)} in {args.manifest}."
        )

    train_rows, val_rows, test_rows = split_rows(labeled, args.seed)
    train_data = collect_dataset(train_rows, root)
    val_data = collect_dataset(val_rows, root)
    test_data = collect_dataset(test_rows, root)

    X_all = []
    y_all = []
    for i, (_, img, gt) in enumerate(train_data):
        X = features_from_image(img)
        y = mask_to_labels(gt)
        xs, ys = sample_pixels(X, y, per_class=args.samples_per_class, seed=args.seed + i)
        if xs.size == 0:
            continue
        X_all.append(xs)
        y_all.append(ys)

    if not X_all:
        raise SystemExit("No valid training samples were collected from labeled scenes.")

    X_train = np.vstack(X_all)
    y_train = np.concatenate(y_all)

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.seed,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    model.fit(X_train, y_train)

    val_metrics = evaluate_split(model, val_data)
    test_metrics = evaluate_split(model, test_data)

    out_path = Path(args.model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)

    print(f"saved_model={out_path}")
    print(f"train_scenes={len(train_data)} val_scenes={len(val_data)} test_scenes={len(test_data)}")
    print("val_precision={:.4f} val_recall={:.4f} val_f1={:.4f}".format(val_metrics["precision"], val_metrics["recall"], val_metrics["f1"]))
    print("test_precision={:.4f} test_recall={:.4f} test_f1={:.4f}".format(test_metrics["precision"], test_metrics["recall"], test_metrics["f1"]))


if __name__ == "__main__":
    main()
