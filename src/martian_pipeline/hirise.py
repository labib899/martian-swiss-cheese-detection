from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any


def _orbit_dir(orbit_number: int) -> tuple[int, int]:
    start = orbit_number - (orbit_number % 100)
    end = start + 99
    return start, end


def build_hirise_urls(scene_id: str) -> dict[str, str]:
    parts = scene_id.split("_")
    if len(parts) != 3:
        raise ValueError(f"Unexpected scene_id format: {scene_id}")

    phase = parts[0]
    orbit = int(parts[1])
    start, end = _orbit_dir(orbit)

    base_rdr = f"https://hirise-pds.lpl.arizona.edu/PDS/RDR/{phase}/ORB_{start:06d}_{end:06d}/{scene_id}"
    base_extras = f"https://hirise-pds.lpl.arizona.edu/PDS/EXTRAS/RDR/{phase}/ORB_{start:06d}_{end:06d}/{scene_id}"

    return {
        "label": f"{base_rdr}/{scene_id}_RED.LBL",
        "full_jp2": f"https://hirise-pds.lpl.arizona.edu/download/PDS/RDR/{phase}/ORB_{start:06d}_{end:06d}/{scene_id}/{scene_id}_RED.JP2",
        "quicklook_jp2": f"https://hirise-pds.lpl.arizona.edu/download/PDS/EXTRAS/RDR/{phase}/ORB_{start:06d}_{end:06d}/{scene_id}/{scene_id}_RED.QLOOK.JP2",
        "browse_jpg": f"{base_extras}/{scene_id}_RED.browse.jpg",
    }


def download_file(url: str, destination: str | Path) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "curl",
        "-L",
        "--fail",
        "--silent",
        "--show-error",
        "--max-time",
        "180",
        "-o",
        str(destination),
        url,
    ]
    subprocess.run(cmd, check=True)
    return destination


def _extract_float(label_text: str, key: str) -> float | None:
    m = re.search(rf"{re.escape(key)}\s*=\s*([+-]?[0-9]*\.?[0-9]+)", label_text)
    if not m:
        return None
    return float(m.group(1))


def _extract_int(label_text: str, key: str) -> int | None:
    m = re.search(rf"{re.escape(key)}\s*=\s*([0-9]+)", label_text)
    if not m:
        return None
    return int(m.group(1))


def _extract_str(label_text: str, key: str) -> str | None:
    m = re.search(rf"{re.escape(key)}\s*=\s*\"([^\"]+)\"", label_text)
    if not m:
        # Some PDS keys are unquoted (e.g. timestamps).
        m2 = re.search(rf"{re.escape(key)}\s*=\s*([^\n\r]+)", label_text)
        if not m2:
            return None
        value = m2.group(1).strip()
        if value.endswith(","):
            value = value[:-1].strip()
        return value
    return m.group(1)


def parse_hirise_label(label_path: str | Path) -> dict[str, Any]:
    text = Path(label_path).read_text(encoding="utf-8", errors="ignore")

    return {
        "scene_id": _extract_str(text, "OBSERVATION_ID"),
        "acquisition_time": _extract_str(text, "MRO:OBSERVATION_START_TIME"),
        "map_scale_m": _extract_float(text, "MAP_SCALE"),
        "incidence_angle_deg": _extract_float(text, "INCIDENCE_ANGLE"),
        "sub_solar_azimuth_deg": _extract_float(text, "SUB_SOLAR_AZIMUTH"),
        "north_azimuth_deg": _extract_float(text, "NORTH_AZIMUTH"),
        "line_last_pixel": _extract_int(text, "LINE_LAST_PIXEL"),
        "sample_last_pixel": _extract_int(text, "SAMPLE_LAST_PIXEL"),
    }
