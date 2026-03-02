#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from martian_pipeline.hirise import build_hirise_urls, parse_hirise_label


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".gif", ".jp2")
OBS_ID_RE = re.compile(r"([A-Z]{3}_\d{6}_\d{4})")


def run_curl(url: str, destination: Path, timeout_s: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "curl",
        "-L",
        "--fail",
        "--silent",
        "--show-error",
        "--max-time",
        str(timeout_s),
        "-o",
        str(destination),
        url,
    ]
    subprocess.run(cmd, check=True)


def is_direct_image_url(url: str) -> bool:
    clean = url.lower().split("?")[0].split("#")[0]
    return clean.endswith(IMAGE_EXTS)


def extension_from_url(url: str, fallback: str = ".jpg") -> str:
    clean = url.lower().split("?")[0].split("#")[0]
    for ext in IMAGE_EXTS:
        if clean.endswith(ext):
            return ext
    return fallback


def fetch_html(url: str, timeout_s: int) -> str:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=timeout_s) as r:
        raw = r.read()
    return raw.decode("utf-8", errors="ignore")


def extract_image_candidates(page_url: str, html: str) -> list[tuple[str, int]]:
    # Grab tags containing src/href image links and score by explicit width*height when available.
    tag_pat = re.compile(r"<[^>]+(?:src|href)=['\"]([^'\"]+)['\"][^>]*>", re.IGNORECASE)
    width_pat = re.compile(r"\bwidth=['\"]?(\d+)['\"]?", re.IGNORECASE)
    height_pat = re.compile(r"\bheight=['\"]?(\d+)['\"]?", re.IGNORECASE)

    out: list[tuple[str, int]] = []
    for m in tag_pat.finditer(html):
        tag = m.group(0)
        link = m.group(1)
        abs_url = urljoin(page_url, link)
        parsed = urlparse(abs_url)
        if parsed.scheme not in {"http", "https"}:
            continue
        if not is_direct_image_url(abs_url):
            continue

        # Ignore common non-data assets.
        low = abs_url.lower()
        if any(k in low for k in ["logo", "icon", "sprite", "avatar", "banner", "ads", "favicon"]):
            continue

        w = width_pat.search(tag)
        h = height_pat.search(tag)
        area = 0
        if w and h:
            area = int(w.group(1)) * int(h.group(1))

        # Mild semantic bonus for likely science images.
        bonus = 0
        if any(k in low for k in ["mars", "moc", "hirise", "polar", "swiss", "south"]):
            bonus += 1000
        out.append((abs_url, area + bonus))

    # Deduplicate while keeping best score for each URL.
    best: dict[str, int] = {}
    for u, s in out:
        if u not in best or s > best[u]:
            best[u] = s

    ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)
    return ranked


def safe_scene_id(idx: int, url: str) -> str:
    obs = OBS_ID_RE.search(url)
    if obs:
        return obs.group(1)
    return f"PAPER22_{idx:02d}"


def download_row(
    row: dict[str, str],
    output_root: Path,
    timeout_s: int,
    min_file_size: int,
) -> dict[str, str]:
    idx = int(row["index"])
    sensor = row["sensor"].strip()
    source_url = row["source_url"].strip()
    scene_id = safe_scene_id(idx, source_url)
    scene_dir = output_root / scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)

    year = row.get("date_str", "")[:4] if row.get("date_str") else ""

    status = "ok"
    note = ""
    resolved_url = ""
    label_path_rel = ""
    pixel_size_m = ""
    incidence = ""
    azimuth = ""

    try:
        # HiRISE observation pages can be converted to direct archive downloads.
        obs = OBS_ID_RE.search(source_url)
        if obs:
            obs_id = obs.group(1)
            urls = build_hirise_urls(obs_id)
            image_path = scene_dir / f"{obs_id}_RED.jpg"
            label_path = scene_dir / f"{obs_id}_RED.LBL"

            run_curl(urls["browse_jpg"], image_path, timeout_s=timeout_s)
            run_curl(urls["label"], label_path, timeout_s=timeout_s)

            meta = parse_hirise_label(label_path)
            pixel_size_m = "" if meta.get("map_scale_m") is None else str(meta["map_scale_m"])
            incidence = "" if meta.get("incidence_angle_deg") is None else str(meta["incidence_angle_deg"])
            azimuth = "" if meta.get("sub_solar_azimuth_deg") is None else str(meta["sub_solar_azimuth_deg"])
            label_path_rel = str(label_path.relative_to(ROOT))
            resolved_url = urls["browse_jpg"]
            scene_id = obs_id
        elif is_direct_image_url(source_url):
            ext = extension_from_url(source_url, fallback=".jpg")
            image_path = scene_dir / f"{scene_id}{ext}"
            run_curl(source_url, image_path, timeout_s=timeout_s)
            resolved_url = source_url
        else:
            html = fetch_html(source_url, timeout_s=timeout_s)
            candidates = extract_image_candidates(source_url, html)
            if not candidates:
                raise RuntimeError("No image candidates found on source page")

            image_path = scene_dir / f"{scene_id}.jpg"
            download_errors: list[str] = []
            ok = False
            for candidate_url, _score in candidates[:40]:
                try:
                    tmp_ext = extension_from_url(candidate_url, fallback=".jpg")
                    tmp_path = scene_dir / f"{scene_id}{tmp_ext}"
                    run_curl(candidate_url, tmp_path, timeout_s=timeout_s)
                    if tmp_path.stat().st_size < min_file_size:
                        tmp_path.unlink(missing_ok=True)
                        download_errors.append(f"too small: {candidate_url}")
                        continue
                    if tmp_path != image_path:
                        tmp_path.rename(image_path)
                    resolved_url = candidate_url
                    ok = True
                    break
                except Exception as e:  # noqa: BLE001
                    download_errors.append(f"{candidate_url}: {e}")
            if not ok:
                raise RuntimeError("Failed all candidates: " + " | ".join(download_errors[:5]))

        # Use a conservative quality note for non-official sources.
        parsed = urlparse(resolved_url or source_url)
        host = parsed.netloc.lower()
        if "autoevolution.com" in host:
            note = "third_party_source"
        elif any(k in host for k in ["hirise", "msss.com", "jpl.nasa.gov", "uahirise.org"]):
            note = "official_or_institutional"
        else:
            note = "institutional_or_unverified"

    except Exception as e:  # noqa: BLE001
        status = "error"
        note = str(e)
        image_path = scene_dir / f"{scene_id}.jpg"

    image_path_rel = str(image_path.relative_to(ROOT))
    return {
        "scene_id": scene_id,
        "sensor": sensor,
        "year": year,
        "image_path": image_path_rel,
        "ground_truth_path": "",
        "label_path": label_path_rel,
        "pixel_size_m": pixel_size_m,
        "solar_incidence_deg": incidence,
        "solar_azimuth_deg": azimuth,
        "source_url": source_url,
        "resolved_url": resolved_url,
        "status": status,
        "notes": note,
    }


def load_sources(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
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
        "source_url",
        "resolved_url",
        "status",
        "notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the 22-source dataset listed in paper supplementary material")
    parser.add_argument("--sources", default="data/sources/paper22_sources.csv")
    parser.add_argument("--output-root", default="data/raw/paper22")
    parser.add_argument("--manifest", default="data/manifest_paper22.csv")
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--min-file-size", type=int, default=25000)
    args = parser.parse_args()

    sources_path = ROOT / args.sources
    output_root = ROOT / args.output_root
    manifest_path = ROOT / args.manifest

    rows = load_sources(sources_path)
    out: list[dict[str, str]] = []
    for row in rows:
        idx = row.get("index", "?")
        print(f"[{idx}] downloading {row.get('source_url','')}")
        result = download_row(row, output_root, timeout_s=args.timeout, min_file_size=args.min_file_size)
        out.append(result)
        print(f"    status={result['status']} scene_id={result['scene_id']} resolved={result['resolved_url']}")

    write_manifest(manifest_path, out)

    ok = sum(1 for r in out if r["status"] == "ok")
    err = len(out) - ok
    print(f"\nDone. ok={ok} error={err}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
