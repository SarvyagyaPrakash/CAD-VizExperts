"""Phase 4: High-resolution composite CAD-vs-Real visualization and submission sheet."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.evidence import PartEvidence

GREEN = (50, 220, 70)
RED = (45, 45, 245)
GRAY = (150, 150, 150)


def _short_label_name(name: str) -> str:
    """Shorten verbose CAD BRep names for clean on-image labels while preserving IDs."""
    m = re.match(r"hex nut.*?(\d+\.\d+)$", name)
    if m:
        return f"hex_nut_{m.group(1)}"
    if len(name) > 22:
        return name[:19] + "..."
    return name


def _draw_dashed_contour(
    img: np.ndarray,
    contour: np.ndarray,
    color: Tuple[int, int, int],
    thickness: int = 4,
    dash_px: int = 18,
    gap_px: int = 12,
) -> None:
    """Draw a dashed ghost outline along a contour."""
    pts = contour.reshape(-1, 2)
    if len(pts) < 2:
        return
    # Walk along contour segments accumulating arc length
    draw_on = True
    acc = 0.0
    n = len(pts)
    for i in range(n):
        p1 = pts[i].astype(np.float32)
        p2 = pts[(i + 1) % n].astype(np.float32)
        seg_len = float(np.linalg.norm(p2 - p1))
        if seg_len < 1e-3:
            continue
        pos = 0.0
        while pos < seg_len:
            limit = dash_px if draw_on else gap_px
            step = min(seg_len - pos, limit - acc)
            a = p1 + (p2 - p1) * (pos / seg_len)
            b = p1 + (p2 - p1) * ((pos + step) / seg_len)
            if draw_on:
                cv2.line(
                    img,
                    (int(round(a[0])), int(round(a[1]))),
                    (int(round(b[0])), int(round(b[1]))),
                    color,
                    thickness,
                    cv2.LINE_AA,
                )
            pos += step
            acc += step
            if acc >= limit - 1e-3:
                acc = 0.0
                draw_on = not draw_on


def _draw_panel_annotations(
    panel: np.ndarray,
    mask_2d: np.ndarray,
    evidence_list: List[PartEvidence],
    dashed_absent: bool,
) -> np.ndarray:
    """Draw outlines and non-overlapping name+confidence labels on a single panel."""
    out = panel.copy()
    h, w = out.shape[:2]
    ev_map: Dict[int, PartEvidence] = {e.stencil_value: e for e in evidence_list}

    # Translucent ghost fill for absent parts on the real photo
    if dashed_absent:
        ghost_overlay = out.copy()
        for ev in evidence_list:
            if ev.label == "ABSENT":
                ghost_overlay[mask_2d == ev.stencil_value] = RED
        out = cv2.addWeighted(out, 0.85, ghost_overlay, 0.15, 0)

    # First pass: draw all contours
    thick = max(6, int(round(min(w, h) / 360.0)))
    for sid, ev in sorted(ev_map.items()):
        part_bin = (mask_2d == sid).astype(np.uint8)
        if int(part_bin.sum()) == 0:
            continue
        contours, _ = cv2.findContours(part_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if ev.label == "PRESENT":
            cv2.drawContours(out, contours, -1, GREEN, thick, lineType=cv2.LINE_AA)
        elif ev.label == "ABSENT":
            if dashed_absent:
                for c in contours:
                    _draw_dashed_contour(out, c, RED, thickness=thick + 2, dash_px=28, gap_px=14)
            else:
                cv2.drawContours(out, contours, -1, RED, thick, lineType=cv2.LINE_AA)
        else:
            cv2.drawContours(out, contours, -1, GRAY, max(2, thick // 2), lineType=cv2.LINE_AA)

    # Second pass: place labels for verifiable parts
    placed_boxes: List[Tuple[int, int, int, int]] = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(1.05, min(w, h) / 1700.0)
    font_thick = max(3, int(round(font_scale * 2.2)))

    # Sort smallest parts first so small fasteners get priority near their centroids
    verifiable_evs = sorted(
        [e for e in evidence_list if e.verifiable],
        key=lambda e: e.area_px,
    )

    for ev in verifiable_evs:
        part_bin = (mask_2d == ev.stencil_value).astype(np.uint8)
        ys, xs = np.where(part_bin > 0)
        if len(xs) == 0:
            continue
        cx, cy = int(np.mean(xs)), int(np.mean(ys))

        short = _short_label_name(ev.name)
        rev_tag = " [?]" if ev.needs_human_review else ""
        text = f"{short} ({ev.confidence:.2f}){rev_tag}"
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, font_thick)

        lx = max(12, min(w - tw - 16, cx - tw // 2))
        ly = max(th + 14, min(h - 14, cy))

        # Spiral / vertical nudge to avoid overlapping existing labels
        for step in range(40):
            box = (lx - 6, ly - th - 6, lx + tw + 6, ly + baseline + 4)
            overlap = any(
                not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                for b in placed_boxes
            )
            if not overlap:
                break
            offset = ((step // 2) + 1) * (th + 16)
            cand_y = cy + offset if step % 2 == 0 else cy - offset
            ly = max(th + 14, min(h - 14, cand_y))

        box = (lx - 6, ly - th - 6, lx + tw + 6, ly + baseline + 4)
        placed_boxes.append(box)

        if abs(lx + tw // 2 - cx) > 24 or abs(ly - cy) > 24:
            cv2.line(out, (cx, cy), (lx + tw // 2, ly - th // 2), (245, 245, 245), 2, cv2.LINE_AA)
            cv2.circle(out, (cx, cy), 5, (0, 255, 255), -1, cv2.LINE_AA)

        bg = (15, 75, 20) if ev.label == "PRESENT" else (20, 20, 120)
        border = GREEN if ev.label == "PRESENT" else RED
        cv2.rectangle(out, (box[0], box[1]), (box[2], box[3]), bg, -1)
        cv2.rectangle(out, (box[0], box[1]), (box[2], box[3]), border, 3)
        cv2.putText(out, text, (lx, ly), font, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)

    return out


def render_verification_composite(
    cad_bgr: np.ndarray,
    cad_mask: np.ndarray,
    real_bgr: np.ndarray,
    warped_mask: np.ndarray,
    evidence_list: List[PartEvidence],
    title_prefix: str,
    out_path: Path,
) -> None:
    """Render side-by-side composite PNG (Left: CAD, Right: Real) with title & legend."""
    left = _draw_panel_annotations(cad_bgr, cad_mask, evidence_list, dashed_absent=False)
    right = _draw_panel_annotations(real_bgr, warped_mask, evidence_list, dashed_absent=True)

    # Match panel heights if CAD and Real resolutions ever differ
    if left.shape[0] != right.shape[0]:
        target_h = right.shape[0]
        new_w = int(round(left.shape[1] * (target_h / float(left.shape[0]))))
        left = cv2.resize(left, (new_w, target_h), interpolation=cv2.INTER_AREA)

    # Add sub-panel headers
    sub_h = 72
    lw, rw = left.shape[1], right.shape[1]
    left_hdr = np.full((sub_h, lw, 3), 28, dtype=np.uint8)
    right_hdr = np.full((sub_h, rw, 3), 28, dtype=np.uint8)
    cv2.putText(left_hdr, "CAD Reference (Mask Outlines)", (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (230, 230, 230), 2, cv2.LINE_AA)
    cv2.putText(right_hdr, "Real Photo (Aligned + Ghost Outlines)", (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (230, 230, 230), 2, cv2.LINE_AA)

    left_full = np.vstack([left_hdr, left])
    right_full = np.vstack([right_hdr, right])
    divider = np.full((left_full.shape[0], 10, 3), 50, dtype=np.uint8)
    body = np.hstack([left_full, divider, right_full])

    # Top title + legend banner
    total_w = body.shape[1]
    banner_h = 150
    banner = np.full((banner_h, total_w, 3), 18, dtype=np.uint8)

    present_cnt = sum(1 for e in evidence_list if e.label == "PRESENT")
    absent_cnt = sum(1 for e in evidence_list if e.label == "ABSENT")
    verifiable_cnt = present_cnt + absent_cnt
    unverifiable_cnt = sum(1 for e in evidence_list if not e.verifiable)

    title = (
        f"{title_prefix}   |   Present: {present_cnt}/{verifiable_cnt}   |   "
        f"Absent: {absent_cnt}   |   Not Verifiable: {unverifiable_cnt}"
    )
    cv2.putText(banner, title, (36, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.45, (255, 255, 255), 3, cv2.LINE_AA)

    # Legend items
    lx = 36
    ly = 115
    cv2.rectangle(banner, (lx, ly - 24), (lx + 40, ly + 4), GREEN, 3)
    cv2.putText(banner, "Present (found)", (lx + 54, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (220, 245, 220), 2, cv2.LINE_AA)

    lx += 360
    cv2.line(banner, (lx, ly - 10), (lx + 16, ly - 10), RED, 4)
    cv2.line(banner, (lx + 24, ly - 10), (lx + 40, ly - 10), RED, 4)
    cv2.putText(banner, "Absent (ghost outline)", (lx + 54, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (220, 220, 250), 2, cv2.LINE_AA)

    lx += 460
    cv2.rectangle(banner, (lx, ly - 24), (lx + 40, ly + 4), GRAY, 2)
    cv2.putText(banner, "Not verifiable (tiny/hidden)", (lx + 54, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (190, 190, 190), 2, cv2.LINE_AA)

    lx += 540
    cv2.putText(banner, "[?] Needs human review", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (120, 220, 255), 2, cv2.LINE_AA)

    composite = np.vstack([banner, body])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), composite)


def build_submission_sheet(image_paths: List[Path], out_path: Path, target_width: int = 2800) -> None:
    """Stack all composite case images vertically into one high-resolution submission sheet."""
    panels: List[np.ndarray] = []
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        if w != target_width:
            nh = int(round(h * (target_width / float(w))))
            img = cv2.resize(img, (target_width, nh), interpolation=cv2.INTER_AREA)
        panels.append(img)
        panels.append(np.full((24, target_width, 3), 255, dtype=np.uint8))

    if not panels:
        raise ValueError("No composite images found to build submission_sheet.png")

    sheet = np.vstack(panels[:-1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)
