# Martian Swiss Cheese Reproduction Pipeline

This repository provides an executable pipeline to reproduce the workflow described in:

**Nascimento et al. (2025), _Martian Swiss Cheese detection and volume estimation using shape from shading in very high-resolution imagery_, Earth Science Informatics.**

The pipeline reproduces the core stages from the paper:

1. Image highlighting with gamma gain.
2. Canny edge extraction.
3. Contour fill + dilation.
4. Gaussian smoothing + erosion.
5. Canny refinement.
6. Polygon closure (`cv2.approxPolyDP`).
7. Final edge overlay and mask extraction.
8. Metric evaluation against ground truth (precision, recall, F1, quality).
9. Shape-from-shading based area/volume extraction.
10. Optional segment-based height estimation (`h = L * pixelsize * tan(theta)`).

## 1) Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Download the two HiRISE scenes used in the paper

```bash
python scripts/download_hirise.py --variant browse_jpg
```

This downloads:

- `PSP_004000_0945` (2007-06-04)
- `ESP_020746_0945` (2010-12-30)

and creates/updates `data/manifest.csv` using metadata from each `.LBL` file (pixel scale and solar geometry).

Notes:

- `browse_jpg` is fastest for experimentation.
- For higher-fidelity reproduction, switch to `--variant quicklook_jp2` or `--variant full_jp2`.

## 2b) Download the larger 22-source supplementary dataset

```bash
python scripts/download_paper22_dataset.py
```

This uses the paper's supplementary source table and writes:

- source list: `data/sources/paper22_sources.csv`
- downloaded images: `data/raw/paper22/<scene_id>/...`
- manifest: `data/manifest_paper22.csv`
- ready-only manifest (successful downloads only): `data/manifest_paper22_ok.csv`

Notes:

- In current tests, 20/22 sources download successfully.
- Two sources are unstable/blocked (`autoevolution` and one duplicate MOC URL).
- The paper states data should be requested from the corresponding author; reference masks are not provided in the supplementary file.

## 3) Run the full pipeline

```bash
python scripts/run_pipeline.py --config configs/paper_repro.yaml
```

## 4) Output files

Main outputs are written to `outputs/paper_repro/`:

- `metrics_per_scene.csv`
- `metrics_summary.csv`
- `scene_measurements.csv`
- `feature_measurements.csv`
- `temporal_comparison.csv`
- `scenes/<scene_id>/mask.png`
- `scenes/<scene_id>/overlay.png`
- optional stage-by-stage intermediates

## 5) Reproducing Table 1 / Table 2 style metrics

The paper metrics require manual reference masks per image.

1. Put binary masks in `data/ground_truth/`.
2. Fill `ground_truth_path` for each scene in `data/manifest.csv`.
3. Re-run the pipeline.

`metrics_summary.csv` reports mean ± std for recall/precision/F1/quality, matching the paper's reporting style.

## 6) Reproducing area/volume temporal analysis (Table 3 / Table 4 style)

Run the pipeline on aligned multi-temporal scenes (e.g., 2007 vs 2010).

- Per-scene area/volume: `scene_measurements.csv`
- Per-feature connected-component area/volume: `feature_measurements.csv`
- Inter-year increase report: `temporal_comparison.csv`

By default, only the top 3 largest detected components per scene are retained for
feature-level temporal comparison (`sfs.max_features_per_scene`).

## 7) Optional height analysis (Table 6 style)

1. Create `data/segments/segments.csv` with columns:
   - `scene_id,segment_id,segment_type,x1,y1,x2,y2`
2. Set in `configs/paper_repro.yaml`:
   - `height.enabled: true`
3. Run pipeline.

Outputs:

- `height_segments.csv`
- `height_summary.csv`

## Practical notes

- The paper does not publish exact tuning values for all OpenCV parameters. This pipeline keeps all parameters configurable in YAML.
- The original paper used Matlab R2018b for SfS; this implementation uses a Python SfS approximation (normal estimation + Frankot-Chellappa integration) to keep the pipeline executable end-to-end in one environment.
- Supervised training requires binary reference masks (`ground_truth_path`). Without masks, precision/recall/F1/quality cannot be computed and no supervised model training is possible.

## Optional supervised baseline training

After adding ground-truth masks in your manifest (`ground_truth_path`):

```bash
python scripts/train_pixel_rf.py --manifest data/manifest_paper22_ok.csv
```

This trains a pixel-wise RandomForest baseline and reports validation/test precision, recall, and F1.

## Synthetic data + training

Generate a synthetic labeled dataset and train directly:

```bash
python scripts/generate_synthetic_dataset.py --num-images 240 --manifest data/manifest_synthetic.csv
python scripts/train_pixel_rf.py --manifest data/manifest_synthetic.csv --model-out outputs/models/rf_pixel_synthetic.joblib
```

Synthetic generator script:

- `scripts/generate_synthetic_dataset.py`

## Single-image inference

You can run pit detection + area + SfS depth/volume from one image:

```bash
python scripts/infer_single_image.py \
  --image data/raw/hirise/PSP_004000_0945/PSP_004000_0945_RED.jpg \
  --label data/raw/hirise/PSP_004000_0945/PSP_004000_0945_RED.LBL \
  --output-dir outputs/inference_single/PSP_004000_0945
```

Outputs:

- `mask.png` (detected pits)
- `overlay.png` (edges over image)
- `depth_map_visual.png` (SfS depth map visualization)
- `pits.csv` (per-pit area/volume/depth estimates)
- `summary.json` (global totals)
