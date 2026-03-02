# Data Layout

- `manifest.csv`: scene manifest used by the pipeline.
- `raw/`: downloaded or manually collected source imagery.
- `ground_truth/`: binary masks used for metric evaluation.
- `segments/segments.csv`: optional manual segments for height estimation.

## Manifest Columns

- `scene_id`: unique image identifier.
- `sensor`: e.g., `MOC` or `HiRISE`.
- `year`: acquisition year.
- `image_path`: relative path to grayscale image.
- `ground_truth_path`: relative path to binary mask (optional).
- `label_path`: path to HiRISE label (`.LBL`) for metadata auto-fill (optional for non-HiRISE).
- `pixel_size_m`: native map scale in meters per pixel.
- `solar_incidence_deg`: incidence angle in degrees.
- `solar_azimuth_deg`: solar azimuth in degrees.

## Optional Height Segments CSV

`segments/segments.csv` expected columns:

- `scene_id,segment_id,segment_type,x1,y1,x2,y2`

`segment_type` should be either `shadow` or `illuminated`.
