"""Phase 6: Robustness stress-testing under brightness/contrast jitter, shifts, rotations, and blur."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np

from src.alignment import align_case
from src.device import set_deterministic
from src.evidence import evaluate_parts
from src.io_utils import discover_case_files, load_image_bgr, load_mask_unchanged, load_part_map


def _jitter_bright(img: np.ndarray) -> np.ndarray:
    return np.clip(img.astype(np.float32) * 1.20 + 22.0, 0, 255).astype(np.uint8)


def _jitter_dark(img: np.ndarray) -> np.ndarray:
    return np.clip(img.astype(np.float32) * 0.80 - 20.0, 0, 255).astype(np.uint8)


def _shift_img(img: np.ndarray, dx: float = 10.0, dy: float = -8.0) -> np.ndarray:
    h, w = img.shape[:2]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _rotate_img(img: np.ndarray, angle_deg: float = 2.0) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _blur_img(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(img, (7, 7), 1.5)


PERTURBATIONS: List[Tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
    ("bright_+20%_beta+22", _jitter_bright),
    ("dark_-20%_beta-20", _jitter_dark),
    ("shift_dx10_dy-8", lambda im: _shift_img(im, 10.0, -8.0)),
    ("rotate_+2.0deg", lambda im: _rotate_img(im, 2.0)),
    ("gaussian_blur_7x7", _blur_img),
]


def run_robustness(case_dir: Path, real_path: Path, out_dir: Path, min_area_px: int = 250) -> dict:
    """Run baseline vs perturbed real photos and measure decision stability."""
    set_deterministic(42)
    files = discover_case_files(case_dir, real_path)
    part_map = load_part_map(files.json_path)
    mask_2d = load_mask_unchanged(files.mask_path, expected_ids=set(part_map.keys())).mask_2d
    cad_bgr = load_image_bgr(files.cad_path)
    real_bgr = load_image_bgr(real_path)

    def eval_one(img_bgr: np.ndarray) -> Dict[str, Tuple[str, float]]:
        al = align_case(cad_bgr, mask_2d, img_bgr, part_map, min_area_px=min_area_px)
        evs = evaluate_parts(al.warped_cad_bgr, al.warped_mask, img_bgr, part_map, al.local_shifts, min_area_px=min_area_px)
        return {e.name: (e.label, e.confidence) for e in evs if e.verifiable}

    base = eval_one(real_bgr)
    case_label = case_dir.name if case_dir.name not in {"", "."} else "main"
    print(f"\n=== ROBUSTNESS TEST: {case_label} / {real_path.name} ({len(base)} verifiable parts) ===")
    print(f"{'Perturbation':<24} | {'Stability':>12} | {'Mean |dConf|':>12} | {'Flipped Parts'}")
    print("-" * 85)

    summary_rows = []
    for pname, fn in PERTURBATIONS:
        pert_img = fn(real_bgr)
        pert = eval_one(pert_img)
        same = sum(1 for k, (lbl, _) in base.items() if pert[k][0] == lbl)
        dconf = float(np.mean([abs(pert[k][1] - base[k][1]) for k in base]))
        flipped = [k for k, (lbl, _) in base.items() if pert[k][0] != lbl]
        stab_pct = 100.0 * same / max(1, len(base))
        flip_str = ", ".join(flipped[:4]) + ("..." if len(flipped) > 4 else "") if flipped else "none"
        print(f"{pname:<24} | {same:>2}/{len(base)} ({stab_pct:5.1f}%) | {dconf:>12.4f} | {flip_str}")
        summary_rows.append({
            "perturbation": pname,
            "same": same,
            "total": len(base),
            "stability_pct": round(stab_pct, 2),
            "mean_conf_delta": round(dconf, 4),
            "flipped_parts": flipped,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"robustness_{case_label}_{real_path.stem}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"case": str(case_dir), "real": str(real_path), "results": summary_rows}, f, indent=2)
    print(f"Saved robustness report: {out_json}")
    return {"case": case_label, "results": summary_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6: Robustness testing")
    parser.add_argument("--case", type=Path, default=Path("."), help="Case directory")
    parser.add_argument("--real", type=Path, required=True, help="Real photo path")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory")
    args = parser.parse_args()
    run_robustness(args.case, args.real, args.out)


if __name__ == "__main__":
    main()
