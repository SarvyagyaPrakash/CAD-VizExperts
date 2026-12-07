"""Phase 5: Evaluate predictions against ground_truth.json and run ablation study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.io_utils import discover_case_files, load_image_bgr, load_mask_unchanged, load_part_map
from verify import run_verification


def _report_path_for_image(real_rel: str, out_dir: Path) -> Tuple[Path, Path]:
    """Map a real image path from ground_truth.json to its case dir and report.json path."""
    p = Path(real_rel)
    case_dir = p.parent if str(p.parent) not in {"", "."} else Path(".")
    case_label = case_dir.name if case_dir.name not in {"", "."} else "main"
    report_path = out_dir / f"report_{case_label}_{p.stem}.json"
    return case_dir, report_path


def _save_failure_crop(
    case_dir: Path,
    real_path: Path,
    homography: Optional[np.ndarray],
    stencil_value: int,
    part_name: str,
    pred_label: str,
    gt_label: str,
    out_dir: Path,
) -> None:
    """Save a side-by-side CAD vs Real failure crop for visual debugging."""
    files = discover_case_files(case_dir, real_path)
    pmap = load_part_map(files.json_path)
    mask_2d = load_mask_unchanged(files.mask_path, set(pmap.keys())).mask_2d
    cad_bgr = load_image_bgr(files.cad_path)
    real_bgr = load_image_bgr(real_path)

    if homography is not None:
        h, w = real_bgr.shape[:2]
        warped_mask = cv2.warpPerspective(mask_2d, homography, (w, h), flags=cv2.INTER_NEAREST)
        warped_cad = cv2.warpPerspective(cad_bgr, homography, (w, h), flags=cv2.INTER_LINEAR)
    else:
        warped_mask = mask_2d
        warped_cad = cad_bgr

    part_bin = (warped_mask == stencil_value).astype(np.uint8)
    ys, xs = np.where(part_bin > 0)
    if len(xs) == 0:
        return
    h, w = real_bgr.shape[:2]
    pad = 60
    x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad)
    y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad)

    c_crop = warped_cad[y1:y2, x1:x2].copy()
    r_crop = real_bgr[y1:y2, x1:x2].copy()
    pair = np.hstack([c_crop, r_crop])
    if pair.shape[1] < 480:
        scale = 480.0 / pair.shape[1]
        pair = cv2.resize(pair, (480, int(round(pair.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)

    hdr = np.full((44, pair.shape[1], 3), 25, dtype=np.uint8)
    txt = f"{part_name} | Pred: {pred_label} | GT: {gt_label}"
    cv2.putText(hdr, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 180, 255), 2, cv2.LINE_AA)
    out = np.vstack([hdr, pair])

    fail_dir = out_dir / "failures"
    fail_dir.mkdir(parents=True, exist_ok=True)
    safe_name = part_name.replace(" ", "_").replace("/", "_")
    cv2.imwrite(str(fail_dir / f"{real_path.stem}__{safe_name}.png"), out)


def evaluate(gt_path: Path, out_dir: Path, rerun: bool = False) -> None:
    """Evaluate verification reports against ground_truth.json and run ablation."""
    with open(gt_path, "r", encoding="utf-8") as f:
        gt_data: Dict[str, Dict[str, str]] = json.load(f)

    records: List[dict] = []
    unlabeled_count = 0

    for real_rel, part_gt in gt_data.items():
        case_dir, report_path = _report_path_for_image(real_rel, out_dir)
        if rerun or not report_path.exists():
            run_verification(case_dir, Path(real_rel), out_dir)

        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

        # Load alignment homography if saved in shifts json, else identity
        case_label = case_dir.name if case_dir.name not in {"", "."} else "main"
        shifts_path = out_dir / f"align_{case_label}_{Path(real_rel).stem}_shifts.json"
        H = None
        if shifts_path.exists():
            with open(shifts_path, "r", encoding="utf-8") as sf:
                H = np.array(json.load(sf)["homography"], dtype=np.float64)

        part_lookup = {p["name"]: p for p in report["parts"]}
        for name, gt_label in part_gt.items():
            gt_norm = str(gt_label).strip().upper()
            if gt_norm in {"?", "", "SKIP", "UNKNOWN"}:
                unlabeled_count += 1
                continue
            if gt_norm not in {"PRESENT", "ABSENT"}:
                raise ValueError(f"Invalid label '{gt_label}' for {real_rel} -> {name}. Use PRESENT, ABSENT, or ?.")

            pred = part_lookup.get(name)
            if pred is None or not pred["verifiable"]:
                continue

            rec = {
                "image": real_rel,
                "case_dir": case_dir,
                "H": H,
                "stencil_value": pred["stencil_value"],
                "name": name,
                "gt": gt_norm,
                "pred": pred["label"],
                "e1": pred["e1_counterfactual"],
                "e2": pred["e2_contour_contrast"],
                "e3": pred["e3_sibling"],
                "fused": pred["fused_score"],
            }
            records.append(rec)

    if not records:
        print(f"No labeled entries found in {gt_path} ({unlabeled_count} marked '?').")
        print("Fill in 'PRESENT' or 'ABSENT' in ground_truth.json and re-run: python evaluate.py")
        return

    total = len(records)
    correct = sum(1 for r in records if r["pred"] == r["gt"])
    tp = sum(1 for r in records if r["pred"] == "PRESENT" and r["gt"] == "PRESENT")
    fp = sum(1 for r in records if r["pred"] == "PRESENT" and r["gt"] == "ABSENT")
    fn = sum(1 for r in records if r["pred"] == "ABSENT" and r["gt"] == "PRESENT")
    tn = sum(1 for r in records if r["pred"] == "ABSENT" and r["gt"] == "ABSENT")

    print(f"\n=== EVALUATION SUMMARY ({total} labeled verifiable parts, {unlabeled_count} '?' skipped) ===")
    print(f"Fused Accuracy: {correct}/{total} ({100.0 * correct / total:.2f}%)")
    print("\nConfusion Matrix (rows=Actual, cols=Predicted):")
    print(f"                Pred PRESENT | Pred ABSENT")
    print(f"  Actual PRESENT | {tp:>12} | {fn:>11}")
    print(f"  Actual ABSENT  | {fp:>12} | {tn:>11}")

    failures = [r for r in records if r["pred"] != r["gt"]]
    if failures:
        print(f"\nPer-part errors ({len(failures)}):")
        for r in failures:
            print(f"  [{r['image']}] {r['name']}: Pred={r['pred']} vs GT={r['gt']} (E1={r['e1']}, E2={r['e2']}, E3={r['e3']})")
            _save_failure_crop(
                r["case_dir"], Path(r["image"]), r["H"], r["stencil_value"], r["name"], r["pred"], r["gt"], out_dir
            )
        print(f"Saved failure crops to {out_dir / 'failures'}/")
    else:
        print("\nZero errors!")

    # Ablation study
    print("\n=== ABLATION STUDY (Single Evidence vs Fused) ===")
    def acc_for(pred_fn, subset) -> Tuple[int, int]:
        if not subset:
            return 0, 0
        ok = sum(1 for r in subset if pred_fn(r) == r["gt"])
        return ok, len(subset)

    e1_ok, e1_n = acc_for(lambda r: "PRESENT" if (r["e1"] or 0.0) >= 0 else "ABSENT", records)
    e2_ok, e2_n = acc_for(lambda r: "PRESENT" if (r["e2"] or 0.0) >= 0 else "ABSENT", records)
    e3_sub = [r for r in records if r["e3"] is not None]
    e3_ok, e3_n = acc_for(lambda r: "PRESENT" if r["e3"] >= 0 else "ABSENT", e3_sub)
    e12_ok, e12_n = acc_for(
        lambda r: "PRESENT" if (0.35 * np.clip((r["e1"] or 0.0) * 3.0, -1, 1) + 0.35 * (r["e2"] or 0.0)) >= 0 else "ABSENT",
        records,
    )

    print(f"  E1 only (Counterfactual): {e1_ok}/{e1_n} ({100.0 * e1_ok / e1_n:.1f}%)")
    print(f"  E2 only (Contour+Contr.): {e2_ok}/{e2_n} ({100.0 * e2_ok / e2_n:.1f}%)")
    if e3_n:
        print(f"  E3 only (Sibling, n={e3_n}): {e3_ok}/{e3_n} ({100.0 * e3_ok / e3_n:.1f}%)")
    print(f"  E1 + E2                 : {e12_ok}/{e12_n} ({100.0 * e12_ok / e12_n:.1f}%)")
    print(f"  Fused (E1 + E2 + E3)    : {correct}/{total} ({100.0 * correct / total:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate verification results against ground_truth.json")
    parser.add_argument("--gt", type=Path, default=Path("ground_truth.json"), help="Path to ground_truth.json")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Outputs directory")
    parser.add_argument("--rerun", action="store_true", help="Re-run verify.py before evaluating")
    args = parser.parse_args()
    evaluate(args.gt, args.out, rerun=args.rerun)


if __name__ == "__main__":
    main()
