#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import confusion_matrix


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
        val_idx = idx[n_train:-1]
    return [rows[i] for i in train_idx], [rows[i] for i in val_idx], [rows[i] for i in test_idx]


def to_binary(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).astype(np.uint8)


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    dice = f1
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "dice": dice,
        "accuracy": accuracy,
        "specificity": specificity,
    }


@dataclass
class EvalResult:
    summary: dict[str, float]
    per_scene: list[dict[str, str]]


def evaluate_rows(model, rows: list[dict[str, str]], root: Path, pred_dir: Path | None = None) -> EvalResult:
    tp_total = fp_total = fn_total = tn_total = 0
    per_scene: list[dict[str, str]] = []

    for row in rows:
        scene_id = row["scene_id"]
        ip = resolve(root, row["image_path"])
        gp = resolve(root, row["ground_truth_path"])

        img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
        if img is None or gt is None:
            continue
        if gt.shape != img.shape:
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        X = features_from_image(img)
        pred = model.predict(X).reshape(img.shape).astype(np.uint8)
        gt_bin = to_binary(gt)

        tn, fp, fn, tp = confusion_matrix(gt_bin.reshape(-1), pred.reshape(-1), labels=[0, 1]).ravel()
        tp_total += int(tp)
        fp_total += int(fp)
        fn_total += int(fn)
        tn_total += int(tn)

        m = metrics_from_counts(int(tp), int(fp), int(fn), int(tn))
        per_scene.append(
            {
                "scene_id": scene_id,
                "precision": f"{m['precision']:.6f}",
                "recall": f"{m['recall']:.6f}",
                "f1": f"{m['f1']:.6f}",
                "iou": f"{m['iou']:.6f}",
                "accuracy": f"{m['accuracy']:.6f}",
            }
        )

        if pred_dir is not None:
            pred_out = pred_dir / f"{scene_id}_pred.png"
            pred_out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(pred_out), pred * 255)

    summary = metrics_from_counts(tp_total, fp_total, fn_total, tn_total)
    summary.update({"tp": float(tp_total), "fp": float(fp_total), "fn": float(fn_total), "tn": float(tn_total)})
    return EvalResult(summary=summary, per_scene=per_scene)


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained pixel RF model")
    parser.add_argument("--manifest", default="data/manifest_synthetic.csv")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", default="outputs/evaluation")
    parser.add_argument("--save-preds", action="store_true")
    args = parser.parse_args()

    root = Path.cwd()
    out_dir = root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model = joblib.load(root / args.model)
    rows = read_manifest(root / args.manifest)

    labeled = []
    for r in rows:
        if str(r.get("status", "")).strip().lower() not in {"", "ok"}:
            continue
        gp = r.get("ground_truth_path", "").strip()
        ip = r.get("image_path", "").strip()
        if not gp or not ip:
            continue
        if resolve(root, gp).exists() and resolve(root, ip).exists():
            labeled.append(r)

    if len(labeled) < 3:
        raise SystemExit(f"Need >=3 labeled scenes. Found {len(labeled)}")

    train_rows, val_rows, test_rows = split_rows(labeled, args.seed)

    pred_root = out_dir / "pred_masks" if args.save_preds else None
    train_eval = evaluate_rows(model, train_rows, root, pred_root / "train" if pred_root else None)
    val_eval = evaluate_rows(model, val_rows, root, pred_root / "val" if pred_root else None)
    test_eval = evaluate_rows(model, test_rows, root, pred_root / "test" if pred_root else None)
    all_eval = evaluate_rows(model, labeled, root, pred_root / "all" if pred_root else None)

    summary = {
        "train": train_eval.summary,
        "val": val_eval.summary,
        "test": test_eval.summary,
        "all": all_eval.summary,
        "counts": {
            "n_labeled": len(labeled),
            "n_train": len(train_rows),
            "n_val": len(val_rows),
            "n_test": len(test_rows),
            "seed": args.seed,
        },
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(out_dir / "per_scene_train.csv", train_eval.per_scene)
    write_csv(out_dir / "per_scene_val.csv", val_eval.per_scene)
    write_csv(out_dir / "per_scene_test.csv", test_eval.per_scene)

    def fmt(name: str, d: dict[str, float]) -> str:
        return (
            f"{name}: precision={d['precision']:.4f} recall={d['recall']:.4f} "
            f"f1={d['f1']:.4f} iou={d['iou']:.4f} acc={d['accuracy']:.4f}"
        )

    print(fmt("train", train_eval.summary))
    print(fmt("val", val_eval.summary))
    print(fmt("test", test_eval.summary))
    print(fmt("all", all_eval.summary))
    print(f"summary_json={out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
