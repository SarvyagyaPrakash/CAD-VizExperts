"""I/O utilities for loading CAD renders, part-ID masks, JSON maps, and real photos.

All loaders are generic and never hard-code file names, JSON keys, or mask channels.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class CaseFiles:
    """Paths to all files belonging to a single inspection case."""

    case_dir: Path
    json_path: Path
    cad_path: Path
    mask_path: Path
    default_real_path: Optional[Path]
    all_real_paths: List[Path]


@dataclass
class MaskLoadResult:
    """Loaded 2D part-ID mask along with channel inspection diagnostics."""

    mask_2d: np.ndarray
    raw_shape: Tuple[int, ...]
    raw_dtype: str
    selected_channel: Optional[int]
    channel_uniques: Dict[int, List[Tuple[int, int]]]


def discover_case_files(case_dir: Path, real_path: Optional[Path] = None) -> CaseFiles:
    """Discover JSON, CAD render, mask, and real photo(s) in a case directory.

    Supports both naming styles:
      - FG_*.png / Mask_*.bmp / BG_*.png
      - *_CAD.* / *_Mask.* / *_Real.*
    """
    case_dir = Path(case_dir)
    if not case_dir.is_dir():
        raise FileNotFoundError(f"Case directory not found: {case_dir}")

    json_candidates = sorted(
        p for p in case_dir.glob("*.json")
        if p.name not in {"ground_truth.json", "report.json"}
    )
    if not json_candidates:
        raise FileNotFoundError(f"No part-mapping JSON file found in {case_dir}")
    json_path = json_candidates[0]

    cad_candidates = sorted(
        list(case_dir.glob("FG_*.png"))
        + list(case_dir.glob("FG_*.jpg"))
        + list(case_dir.glob("*_CAD.*"))
    )
    if not cad_candidates:
        raise FileNotFoundError(f"No CAD render (FG_* or *_CAD.*) found in {case_dir}")
    cad_path = cad_candidates[0]

    mask_candidates = sorted(
        list(case_dir.glob("Mask_*.bmp"))
        + list(case_dir.glob("Mask_*.png"))
        + list(case_dir.glob("*_Mask.*"))
    )
    if not mask_candidates:
        raise FileNotFoundError(f"No mask image (Mask_* or *_Mask.*) found in {case_dir}")
    mask_path = mask_candidates[0]

    all_real = sorted(
        list(case_dir.glob("BG_*.png"))
        + list(case_dir.glob("BG_*.jpg"))
        + list(case_dir.glob("*_Real.*"))
    )

    if real_path is not None:
        resolved_real = Path(real_path)
        if not resolved_real.exists():
            raise FileNotFoundError(f"Real photo not found: {resolved_real}")
        default_real = resolved_real
        if resolved_real not in all_real:
            all_real = [resolved_real] + all_real
    else:
        default_real = all_real[0] if all_real else None

    return CaseFiles(
        case_dir=case_dir,
        json_path=json_path,
        cad_path=cad_path,
        mask_path=mask_path,
        default_real_path=default_real,
        all_real_paths=all_real,
    )


def load_part_map(json_path: Path) -> Dict[int, str]:
    """Load StencilValue -> PartName mapping from a case JSON file.

    Does not assume a fixed top-level key; finds the first list of part dicts.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    entries: Optional[List[dict]] = None
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        for val in data.values():
            if isinstance(val, list) and val and isinstance(val[0], dict):
                entries = val
                break

    if entries is None:
        raise ValueError(f"Could not find a list of part entries in {json_path}")

    part_map: Dict[int, str] = {}
    for item in entries:
        stencil_val = int(item["StencilValue"])
        name = str(item["Name"])
        part_map[stencil_val] = name
    return part_map


def load_mask_unchanged(mask_path: Path, expected_ids: Optional[set[int]] = None) -> MaskLoadResult:
    """Read a mask image unchanged and automatically identify the channel holding part IDs.

    Never assumes BGR vs RGB or channel index; inspects unique values per channel
    and selects the channel that matches expected_ids (or has non-zero values).
    """
    raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise IOError(f"Failed to read mask image: {mask_path}")

    channel_uniques: Dict[int, List[Tuple[int, int]]] = {}

    if raw.ndim == 2:
        vals, counts = np.unique(raw, return_counts=True)
        channel_uniques[0] = [(int(v), int(c)) for v, c in zip(vals, counts)]
        return MaskLoadResult(
            mask_2d=raw.astype(np.int32),
            raw_shape=raw.shape,
            raw_dtype=str(raw.dtype),
            selected_channel=None,
            channel_uniques=channel_uniques,
        )

    best_ch = 0
    best_score = -1
    for ch in range(raw.shape[2]):
        vals, counts = np.unique(raw[:, :, ch], return_counts=True)
        pairs = [(int(v), int(c)) for v, c in zip(vals, counts)]
        channel_uniques[ch] = pairs
        nonzero_vals = {v for v, _ in pairs if v != 0}
        if expected_ids:
            score = len(nonzero_vals & expected_ids)
        else:
            score = len(nonzero_vals)
        if score > best_score:
            best_score = score
            best_ch = ch

    return MaskLoadResult(
        mask_2d=raw[:, :, best_ch].astype(np.int32),
        raw_shape=raw.shape,
        raw_dtype=str(raw.dtype),
        selected_channel=best_ch,
        channel_uniques=channel_uniques,
    )


def load_image_bgr(image_path: Path) -> np.ndarray:
    """Read an image unchanged and convert BGRA -> BGR if an alpha channel is present."""
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Failed to read image: {image_path}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return img[:, :, :3].copy()
    return img
