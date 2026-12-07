"""Phase 1: Data audit for CAD render, part-ID mask, JSON mapping, and real photos."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from src.io_utils import CaseFiles, discover_case_files, load_image_bgr, load_mask_unchanged, load_part_map


@dataclass
class PartAuditRow:
    """Audit summary for a single part in the CAD mask."""

    stencil_value: int
    name: str
    area_px: int
    verifiable: bool
    reason: str


def _distinct_palette(num_ids: int) -> Dict[int, tuple[int, int, int]]:
    """Generate bright, distinct BGR colors for each part ID using golden-ratio hue spacing."""
    colors: Dict[int, tuple[int, int, int]] = {}
    for idx in range(1, num_ids + 1):
        hue = int(((idx * 0.618033988749895) % 1.0) * 179)
        sat = 210 if idx % 2 == 0 else 255
        val = 245 if idx % 3 != 0 else 195
        hsv = np.uint8([[[hue, sat, val]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        colors[idx] = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
    return colors


def render_colored_mask(
    mask_2d: np.ndarray,
    cad_bgr: np.ndarray,
    rows: List[PartAuditRow],
    out_path: Path,
) -> None:
    """Save a high-res colored mask image with part names and IDs labeled on each visible part."""
    h, w = mask_2d.shape
    max_id = max([r.stencil_value for r in rows] + [1])
    palette = _distinct_palette(max_id)

    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for r in rows:
        if r.area_px > 0:
            color_mask[mask_2d == r.stencil_value] = palette[r.stencil_value]

    # Blend colored mask with CAD render so geometry and boundaries stay crisp.
    vis = cv2.addWeighted(cad_bgr, 0.35, color_mask, 0.65, 0)

    # Draw contours and collect label anchor points for visible parts.
    label_boxes: List[tuple[int, int, int, int]] = []
    for r in rows:
        if r.area_px == 0:
            continue
        part_bin = (mask_2d == r.stencil_value).astype(np.uint8)
        contours, _ = cv2.findContours(part_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (255, 255, 255), 1, lineType=cv2.LINE_AA)

        ys, xs = np.where(part_bin > 0)
        cx, cy = int(np.mean(xs)), int(np.mean(ys))

        tag = f"[{r.stencil_value}] {r.name}"
        if not r.verifiable:
            tag += " (tiny)"

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.45, min(w, h) / 4200.0)
        thickness = max(1, int(round(scale * 2.2)))
        (tw, th), baseline = cv2.getTextSize(tag, font, scale, thickness)

        # Nudge label vertically if it overlaps an already placed label.
        lx = max(8, min(w - tw - 12, cx - tw // 2))
        ly = max(th + 10, min(h - 10, cy))
        for _ in range(25):
            box = (lx - 3, ly - th - 4, lx + tw + 3, ly + baseline + 2)
            overlaps = any(
                not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                for b in label_boxes
            )
            if not overlaps:
                break
            ly = ly + th + 10 if ly + th + 20 < h else max(th + 10, ly - th - 12)

        box = (lx - 3, ly - th - 4, lx + tw + 3, ly + baseline + 2)
        label_boxes.append(box)

        # Draw leader line if label moved away from centroid.
        if abs(lx + tw // 2 - cx) > 15 or abs(ly - cy) > 15:
            cv2.line(vis, (cx, cy), (lx + tw // 2, ly - th // 2), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(vis, (cx, cy), 3, (0, 255, 255), -1, cv2.LINE_AA)

        bg_color = (20, 20, 20) if r.verifiable else (30, 30, 120)
        cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), bg_color, -1)
        cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), palette[r.stencil_value], 1)
        cv2.putText(vis, tag, (lx, ly), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def audit_case(
    case_dir: Path,
    case_label: str,
    out_dir: Path,
    min_area_px: int = 250,
) -> List[PartAuditRow]:
    """Run full Phase 1 audit on a case directory and save a colored mask visualization."""
    files: CaseFiles = discover_case_files(case_dir)
    part_map = load_part_map(files.json_path)
    mask_res = load_mask_unchanged(files.mask_path, expected_ids=set(part_map.keys()))
    cad_bgr = load_image_bgr(files.cad_path)

    print(f"\n==================== AUDIT: {case_label} ({case_dir}) ====================")
    print(f"JSON file : {files.json_path.name} ({len(part_map)} parts)")
    print(f"CAD image : {files.cad_path.name} -> shape={cad_bgr.shape[1]}x{cad_bgr.shape[0]} (WxH)")
    print(
        f"Mask image: {files.mask_path.name} -> raw_shape={mask_res.raw_shape}, "
        f"dtype={mask_res.raw_dtype}, selected_channel={mask_res.selected_channel}"
    )

    for ch, pairs in mask_res.channel_uniques.items():
        if len(pairs) <= 2:
            print(f"  Mask channel {ch} unique values: {pairs}")
        else:
            print(f"  Mask channel {ch} unique values ({len(pairs)} values): {pairs}")

    for real_p in files.all_real_paths:
        real_bgr = load_image_bgr(real_p)
        same_size = real_bgr.shape[:2] == cad_bgr.shape[:2]
        print(
            f"Real photo: {real_p.name} -> {real_bgr.shape[1]}x{real_bgr.shape[0]} "
            f"(same size as CAD: {same_size})"
        )

    vals, counts = np.unique(mask_res.mask_2d, return_counts=True)
    area_lookup = {int(v): int(c) for v, c in zip(vals, counts)}

    rows: List[PartAuditRow] = []
    for sid, name in sorted(part_map.items()):
        area = area_lookup.get(sid, 0)
        if area == 0:
            verifiable = False
            reason = "hidden in CAD view (0 px)"
        elif area < min_area_px:
            verifiable = False
            reason = f"not verifiable (< {min_area_px} px)"
        else:
            verifiable = True
            reason = "verifiable"
        rows.append(PartAuditRow(sid, name, area, verifiable, reason))

    print(f"\n{'ID':>4} | {'Part Name':<42} | {'Area (px)':>10} | {'Status'}")
    print("-" * 85)
    for r in rows:
        print(f"{r.stencil_value:>4} | {r.name:<42} | {r.area_px:>10} | {r.reason}")

    verifiable_cnt = sum(1 for r in rows if r.verifiable)
    print(f"\nSummary: {verifiable_cnt}/{len(rows)} parts verifiable (threshold >= {min_area_px} px).")

    out_img = out_dir / f"audit_{case_label}_mask.png"
    render_colored_mask(mask_res.mask_2d, cad_bgr, rows, out_img)
    print(f"Saved colored mask visualization: {out_img}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Audit CAD/Mask/Real data.")
    parser.add_argument("--case", type=Path, default=Path("."), help="Case directory")
    parser.add_argument("--label", type=str, default=None, help="Short label for output files")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--min-area", type=int, default=250, help="Min pixel area to be verifiable")
    args = parser.parse_args()

    label = args.label or (args.case.name if args.case.name not in {"", "."} else "main")
    audit_case(args.case, label, args.out, min_area_px=args.min_area)


if __name__ == "__main__":
    main()
