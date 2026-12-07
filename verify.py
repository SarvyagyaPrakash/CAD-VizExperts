"""Generic CLI for CAD-to-Real part presence verification.

Usage:
  python verify.py --case <folder> --real <photo>
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.alignment import align_case, save_alignment_overlay
from src.device import set_deterministic
from src.evidence import evaluate_parts, evidence_to_dicts
from src.io_utils import discover_case_files, load_image_bgr, load_mask_unchanged, load_part_map
from src.visualize import render_verification_composite


def run_verification(
    case_dir: Path,
    real_path: Path | None,
    out_dir: Path,
    min_area_px: int = 250,
    manual_align: bool = False,
    use_vlm: bool = False,
) -> dict:
    """Run alignment + Phase 3 evidence fusion and save report.json."""
    set_deterministic(42)
    files = discover_case_files(case_dir, real_path)
    if files.default_real_path is None:
        raise FileNotFoundError(f"No real photo found in {case_dir}")

    part_map = load_part_map(files.json_path)
    mask_res = load_mask_unchanged(files.mask_path, expected_ids=set(part_map.keys()))
    cad_bgr = load_image_bgr(files.cad_path)
    real_bgr = load_image_bgr(files.default_real_path)

    align_res = align_case(
        cad_bgr,
        mask_res.mask_2d,
        real_bgr,
        part_map,
        min_area_px=min_area_px,
        manual=manual_align,
    )

    case_label = case_dir.name if case_dir.name not in {"", "."} else "main"
    real_stem = files.default_real_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    overlay_path = out_dir / f"align_{case_label}_{real_stem}_overlay.png"
    save_alignment_overlay(real_bgr, align_res.warped_cad_bgr, align_res.warped_mask, align_res.metrics, overlay_path)

    parts_evidence = evaluate_parts(
        warped_cad_bgr=align_res.warped_cad_bgr,
        warped_mask=align_res.warped_mask,
        real_bgr=real_bgr,
        part_map=part_map,
        local_shifts=align_res.local_shifts,
        min_area_px=min_area_px,
        use_vlm=use_vlm,
    )

    present_cnt = sum(1 for p in parts_evidence if p.label == "PRESENT")
    absent_cnt = sum(1 for p in parts_evidence if p.label == "ABSENT")
    unverifiable_cnt = sum(1 for p in parts_evidence if p.label == "NOT_VERIFIABLE")
    review_cnt = sum(1 for p in parts_evidence if p.needs_human_review)

    report = {
        "case": str(case_dir),
        "real_photo": str(files.default_real_path),
        "alignment": asdict(align_res.metrics),
        "summary": {
            "present": present_cnt,
            "absent": absent_cnt,
            "not_verifiable": unverifiable_cnt,
            "needs_human_review": review_cnt,
        },
        "local_shifts": [asdict(s) for s in align_res.local_shifts.values()],
        "parts": evidence_to_dicts(parts_evidence),
    }

    report_path = out_dir / f"report_{case_label}_{real_stem}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    vis_path = out_dir / f"verify_{case_label}_{real_stem}.png"
    render_verification_composite(
        cad_bgr=cad_bgr,
        cad_mask=mask_res.mask_2d,
        real_bgr=real_bgr,
        warped_mask=align_res.warped_mask,
        evidence_list=parts_evidence,
        title_prefix=f"{case_label} / {real_stem}",
        out_path=vis_path,
    )

    print(f"\n=== VERIFICATION REPORT: {case_label} / {real_stem} ===")
    print(f"Alignment: {align_res.metrics.method} (chamfer={align_res.metrics.chamfer_px}px, overlap={align_res.metrics.boundary_overlap*100:.1f}%)")
    print(f"Summary  : Present={present_cnt} | Absent={absent_cnt} | Not Verifiable={unverifiable_cnt} | Needs Review={review_cnt}")
    print(f"\n{'ID':>3} | {'Part Name':<40} | {'E1':>7} | {'E2':>7} | {'E3':>7} | {'Fused':>6} | {'Label':<14} | {'Conf':>5} | {'Rev'}")
    print("-" * 112)
    for p in parts_evidence:
        if not p.verifiable:
            continue
        e1_s = f"{p.e1_counterfactual:+.3f}" if p.e1_counterfactual is not None else "  n/a "
        e2_s = f"{p.e2_contour_contrast:+.3f}" if p.e2_contour_contrast is not None else "  n/a "
        e3_s = f"{p.e3_sibling:+.3f}" if p.e3_sibling is not None else "  n/a "
        rev_s = "YES" if p.needs_human_review else "-"
        print(f"{p.stencil_value:>3} | {p.name:<40} | {e1_s:>7} | {e2_s:>7} | {e3_s:>7} | {p.fused_score:+.3f} | {p.label:<14} | {p.confidence:>5.2f} | {rev_s}")
    print(f"Saved report: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="CAD-to-Real Part Presence Verification")
    parser.add_argument("--case", type=Path, required=True, help="Path to case directory")
    parser.add_argument("--real", type=Path, default=None, help="Path to real photo")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--min-area", type=int, default=250, help="Minimum pixel area for verifiable parts")
    parser.add_argument("--manual", action="store_true", help="Use manual 4-point alignment")
    parser.add_argument("--use-vlm", action="store_true", help="Enable optional VLM check on uncertain parts")
    args = parser.parse_args()

    run_verification(
        case_dir=args.case,
        real_path=args.real,
        out_dir=args.out,
        min_area_px=args.min_area,
        manual_align=args.manual,
        use_vlm=args.use_vlm,
    )


if __name__ == "__main__":
    main()
