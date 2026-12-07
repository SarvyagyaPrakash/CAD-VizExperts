"""Phase 2: Global CAD-to-Real alignment and per-part local refinement.

Tries in order:
  (a) Pretrained LoFTR (via kornia) + RANSAC homography (SIFT fallback)
  (b) ECC refinement on gradient maps (cv2.findTransformECC)
  (c) Manual 4-point click fallback (if auto-alignment fails self-check or --manual)

Each candidate is scored with a self-check (chamfer distance between CAD edges
and real-photo Canny edges, plus boundary edge overlap), and the best is kept.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from scipy.optimize import minimize

from src.device import get_device, set_deterministic
from src.io_utils import discover_case_files, load_image_bgr, load_mask_unchanged, load_part_map


@dataclass
class AlignmentMetrics:
    """Self-check metrics for a candidate homography."""

    method: str
    chamfer_px: float
    boundary_overlap: float
    score: float  # lower is better
    inliers: int = 0


@dataclass
class PartLocalShift:
    """Per-part local refinement result in the aligned real-photo frame."""

    stencil_value: int
    name: str
    dx: float
    dy: float
    scale: float
    edge_dist_before: float
    edge_dist_after: float


@dataclass
class AlignmentResult:
    """Complete Phase 2 alignment output."""

    homography: np.ndarray
    metrics: AlignmentMetrics
    warped_cad_bgr: np.ndarray
    warped_mask: np.ndarray
    local_shifts: Dict[int, PartLocalShift]


def _auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Compute Canny edges with thresholds adapted to image median brightness."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    med = float(np.median(blurred))
    low = int(max(15, (1.0 - sigma) * med))
    high = int(min(255, max(low + 30, (1.0 + sigma) * med)))
    return cv2.Canny(blurred, low, high)


def _gradient_map(bgr: np.ndarray) -> np.ndarray:
    """Compute normalized Sobel gradient magnitude map in [0, 1] float32."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray = cv2.GaussianBlur(gray, (5, 5), 1.2)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mmax = float(mag.max())
    if mmax > 1e-6:
        mag /= mmax
    return mag


def _cad_object_edges(cad_bgr: np.ndarray, mask_2d: np.ndarray) -> np.ndarray:
    """Extract clean Canny edges belonging to the CAD object (excluding black background)."""
    fg = (mask_2d > 0).astype(np.uint8)
    fg_dilated = cv2.dilate(fg, np.ones((7, 7), np.uint8), iterations=1)
    gray = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY)
    edges = _auto_canny(gray)
    return cv2.bitwise_and(edges, edges, mask=fg_dilated)


def _clean_mask_contour_edges(mask_2d: np.ndarray) -> np.ndarray:
    """Extract geometric part-boundary edges directly from the mask (ignores CAD surface texture)."""
    edges = np.zeros_like(mask_2d, dtype=np.uint8)
    for sid in np.unique(mask_2d):
        if sid == 0:
            continue
        part_bin = (mask_2d == sid).astype(np.uint8)
        cnts, _ = cv2.findContours(part_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(edges, cnts, -1, 255, 1)
    return edges


def _is_valid_homography(H: Optional[np.ndarray], width: int, height: int) -> bool:
    """Reject degenerate or wildly distorted homographies."""
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    area = cv2.contourArea(warped.astype(np.float32))
    img_area = float(width * height)
    if area < 0.15 * img_area or area > 4.0 * img_area:
        return False
    # Check convexity (no self-intersection / flip)
    if not cv2.isContourConvex(warped.astype(np.float32)):
        return False
    return True


def score_homography(
    H: np.ndarray,
    cad_edges: np.ndarray,
    fg_mask: np.ndarray,
    real_dist_map: np.ndarray,
    method: str,
    inliers: int = 0,
) -> AlignmentMetrics:
    """Score a homography using chamfer distance and boundary edge overlap."""
    h, w = real_dist_map.shape
    warped_edges = cv2.warpPerspective(cad_edges, H, (w, h), flags=cv2.INTER_NEAREST)
    ys, xs = np.where(warped_edges > 0)
    if len(xs) < 50:
        return AlignmentMetrics(method=method, chamfer_px=999.0, boundary_overlap=0.0, score=999.0, inliers=inliers)

    dists = real_dist_map[ys, xs]
    chamfer_px = float(np.mean(dists))
    boundary_overlap = float(np.mean(dists <= 5.0))
    # Combined score: lower chamfer and higher overlap is better
    score = chamfer_px - 25.0 * boundary_overlap
    return AlignmentMetrics(
        method=method,
        chamfer_px=round(chamfer_px, 3),
        boundary_overlap=round(boundary_overlap, 4),
        score=round(score, 3),
        inliers=inliers,
    )


def _align_loftr(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    fg_mask: np.ndarray,
    device: torch.device,
    max_side: int = 840,
) -> Tuple[Optional[np.ndarray], int]:
    """(a) Match CAD and Real using pretrained Kornia LoFTR + RANSAC homography."""
    from kornia.feature import LoFTR

    h, w = cad_bgr.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    # LoFTR expects dimensions divisible by 8
    nw = max(64, (nw // 8) * 8)
    nh = max(64, (nh // 8) * 8)
    sx = w / float(nw)
    sy = h / float(nh)

    cad_small = cv2.resize(cad_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    real_small = cv2.resize(real_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    fg_small = cv2.resize(fg_mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
    fg_small = cv2.dilate(fg_small, np.ones((9, 9), np.uint8), iterations=1)

    cad_gray = cv2.cvtColor(cad_small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    real_gray = cv2.cvtColor(real_small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # Use CPU if MPS hits unsupported op; otherwise run on detected device
    run_device = device
    try:
        matcher = LoFTR(pretrained="outdoor").to(run_device).eval()
        t_cad = torch.from_numpy(cad_gray)[None, None].to(run_device)
        t_real = torch.from_numpy(real_gray)[None, None].to(run_device)
        with torch.no_grad():
            out = matcher({"image0": t_cad, "image1": t_real})
    except Exception:
        run_device = torch.device("cpu")
        matcher = LoFTR(pretrained="outdoor").to(run_device).eval()
        t_cad = torch.from_numpy(cad_gray)[None, None].to(run_device)
        t_real = torch.from_numpy(real_gray)[None, None].to(run_device)
        with torch.no_grad():
            out = matcher({"image0": t_cad, "image1": t_real})

    mkpts0 = out["keypoints0"].detach().cpu().numpy()
    mkpts1 = out["keypoints1"].detach().cpu().numpy()
    conf = out["confidence"].detach().cpu().numpy()

    if len(mkpts0) < 8:
        return None, 0

    # Keep only keypoints on the CAD foreground object
    xi = np.clip(np.round(mkpts0[:, 0]).astype(int), 0, nw - 1)
    yi = np.clip(np.round(mkpts0[:, 1]).astype(int), 0, nh - 1)
    keep = (fg_small[yi, xi] > 0) & (conf >= 0.35)
    if np.sum(keep) < 8:
        keep = fg_small[yi, xi] > 0
    if np.sum(keep) < 8:
        return None, 0

    pts0 = mkpts0[keep].copy()
    pts1 = mkpts1[keep].copy()
    pts0[:, 0] *= sx
    pts0[:, 1] *= sy
    pts1[:, 0] *= sx
    pts1[:, 1] *= sy

    H, mask_inliers = cv2.findHomography(
        pts0, pts1, cv2.RANSAC, ransacReprojThreshold=8.0, maxIters=5000, confidence=0.995
    )
    inliers = int(mask_inliers.sum()) if mask_inliers is not None else 0
    return H, inliers


def _align_sift(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    fg_mask: np.ndarray,
) -> Tuple[Optional[np.ndarray], int]:
    """Fallback (a2): SIFT + Lowe ratio test + RANSAC homography."""
    sift = cv2.SIFT_create(nfeatures=3000)
    fg_dil = cv2.dilate(fg_mask.astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1)
    cad_gray = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY)
    real_gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY)

    kp0, des0 = sift.detectAndCompute(cad_gray, fg_dil)
    kp1, des1 = sift.detectAndCompute(real_gray, None)
    if des0 is None or des1 is None or len(kp0) < 8 or len(kp1) < 8:
        return None, 0

    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des0, des1, k=2)
    good = [m for m, n in matches if len((m, n)) == 2 and m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None, 0

    pts0 = np.float32([kp0[m.queryIdx].pt for m in good])
    pts1 = np.float32([kp1[m.trainIdx].pt for m in good])
    H, mask_inliers = cv2.findHomography(pts0, pts1, cv2.RANSAC, ransacReprojThreshold=8.0)
    inliers = int(mask_inliers.sum()) if mask_inliers is not None else 0
    return H, inliers


def _align_ecc(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    fg_mask: np.ndarray,
    H_init: np.ndarray,
    max_side: int = 1000,
) -> Optional[np.ndarray]:
    """(b) ECC refinement on Sobel gradient maps starting from H_init."""
    h, w = real_bgr.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    nw, nh = int(round(w * scale)), int(round(h * scale))

    S = np.diag([scale, scale, 1.0]).astype(np.float64)
    S_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0]).astype(np.float64)
    H_small_init = S @ H_init @ S_inv

    cad_small = cv2.resize(cad_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    real_small = cv2.resize(real_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    fg_small = cv2.resize(fg_mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
    fg_small = cv2.dilate(fg_small, np.ones((15, 15), np.uint8), iterations=1)

    cad_grad = _gradient_map(cad_small)
    real_grad = _gradient_map(real_small)

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-5)
    warp_mat = H_small_init.astype(np.float32)

    try:
        # Note: findTransformECC maps template (real) <- input (cad) when warpMatrix is H
        _, warp_refined = cv2.findTransformECC(
            templateImage=cad_grad,
            inputImage=real_grad,
            warpMatrix=warp_mat,
            motionType=cv2.MOTION_HOMOGRAPHY,
            criteria=criteria,
            inputMask=fg_small,
            gaussFiltSize=5,
        )
        return S_inv @ warp_refined.astype(np.float64) @ S
    except cv2.error:
        return None


def _align_chamfer_powell(
    contour_edges: np.ndarray,
    real_dist_map: np.ndarray,
    H_init: np.ndarray,
) -> np.ndarray:
    """Refine an initial homography by directly minimizing truncated Chamfer distance of clean contours."""
    ys, xs = np.where(contour_edges > 0)
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    if len(pts) > 2500:
        pts = pts[:: max(1, len(pts) // 2500)]
    h, w = real_dist_map.shape
    cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())

    def params_to_H(p: np.ndarray) -> np.ndarray:
        dx, dy, ang, sx, sy = p
        c, s = np.cos(ang), np.sin(ang)
        T1 = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        R = np.array([[c * sx, -s * sy, 0.0], [s * sx, c * sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T2 = np.array([[1.0, 0.0, cx + dx], [0.0, 1.0, cy + dy], [0.0, 0.0, 1.0]], dtype=np.float64)
        return T2 @ R @ T1 @ H_init

    def loss(p: np.ndarray) -> float:
        dx, dy, ang, sx, sy = p
        if abs(dx) > 150 or abs(dy) > 150 or abs(ang) > 0.25 or sx < 0.8 or sx > 1.25 or sy < 0.8 or sy > 1.25:
            return 999.0
        H = params_to_H(p)
        hom = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)
        px = np.round(hom[:, 0]).astype(int)
        py = np.round(hom[:, 1]).astype(int)
        valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        if np.sum(valid) < 50:
            return 999.0
        d = real_dist_map[py[valid], px[valid]]
        return float(np.mean(np.minimum(d, 30.0)))

    res = minimize(
        loss,
        np.array([0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64),
        method="Powell",
        options={"maxiter": 400, "ftol": 1e-3},
    )
    return params_to_H(res.x)


def _align_manual_4pt(cad_bgr: np.ndarray, real_bgr: np.ndarray) -> Optional[np.ndarray]:
    """(c) Interactive OpenCV window where the user clicks 4 matching points on CAD & Real."""
    disp_scale = min(1.0, 700.0 / max(cad_bgr.shape[:2]))
    cad_s = cv2.resize(cad_bgr, (0, 0), fx=disp_scale, fy=disp_scale)
    real_s = cv2.resize(real_bgr, (0, 0), fx=disp_scale, fy=disp_scale)
    w_cad = cad_s.shape[1]
    canvas = np.hstack([cad_s, real_s])
    pts_cad: List[Tuple[float, float]] = []
    pts_real: List[Tuple[float, float]] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if x < w_cad and len(pts_cad) <= len(pts_real):
            pts_cad.append((x / disp_scale, y / disp_scale))
            cv2.circle(canvas, (x, y), 6, (0, 255, 0), -1)
        elif x >= w_cad and len(pts_real) < len(pts_cad):
            pts_real.append(((x - w_cad) / disp_scale, y / disp_scale))
            cv2.circle(canvas, (x, y), 6, (0, 0, 255), -1)

    win = "Click 4 pairs: Left (CAD) then Right (Real) | ESC to cancel"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while len(pts_real) < 4:
        cv2.imshow(win, canvas)
        if cv2.waitKey(30) & 0xFF == 27:
            cv2.destroyWindow(win)
            return None
    cv2.destroyWindow(win)
    H, _ = cv2.findHomography(np.float32(pts_cad), np.float32(pts_real), 0)
    return H


def refine_parts_locally(
    warped_mask: np.ndarray,
    real_dist_map: np.ndarray,
    part_map: Dict[int, str],
    min_area_px: int = 250,
    search_radius: int = 12,
) -> Dict[int, PartLocalShift]:
    """Search a small (+/- search_radius px) window + scale per verifiable part using edge matching."""
    h, w = warped_mask.shape
    shifts: Dict[int, PartLocalShift] = {}
    scales = [0.96, 1.0, 1.04]

    for sid, name in sorted(part_map.items()):
        part_bin = (warped_mask == sid).astype(np.uint8)
        area = int(part_bin.sum())
        if area < min_area_px:
            continue

        contours, _ = cv2.findContours(part_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        pts = np.vstack(contours).reshape(-1, 2).astype(np.float32)
        if len(pts) > 600:
            step = max(1, len(pts) // 600)
            pts = pts[::step]

        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())

        def eval_shift(dx: float, dy: float, sc: float) -> float:
            px = np.round((pts[:, 0] - cx) * sc + cx + dx).astype(int)
            py = np.round((pts[:, 1] - cy) * sc + cy + dy).astype(int)
            valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            if np.sum(valid) < 10:
                return 999.0
            return float(np.mean(real_dist_map[py[valid], px[valid]]))

        base_dist = eval_shift(0.0, 0.0, 1.0)
        best_dist = base_dist
        best_params = (0.0, 0.0, 1.0)

        # Coarse search (step 2 px)
        for sc in scales:
            for dy in range(-search_radius, search_radius + 1, 2):
                for dx in range(-search_radius, search_radius + 1, 2):
                    d = eval_shift(float(dx), float(dy), sc)
                    if d < best_dist:
                        best_dist = d
                        best_params = (float(dx), float(dy), sc)

        # Fine search (+/- 1 px around coarse best)
        bdx, bdy, bsc = best_params
        for dy in [bdy - 1, bdy, bdy + 1]:
            for dx in [bdx - 1, bdx, bdx + 1]:
                d = eval_shift(dx, dy, bsc)
                if d < best_dist:
                    best_dist = d
                    best_params = (dx, dy, bsc)

        shifts[sid] = PartLocalShift(
            stencil_value=sid,
            name=name,
            dx=best_params[0],
            dy=best_params[1],
            scale=best_params[2],
            edge_dist_before=round(base_dist, 3),
            edge_dist_after=round(best_dist, 3),
        )

    return shifts


def align_case(
    cad_bgr: np.ndarray,
    mask_2d: np.ndarray,
    real_bgr: np.ndarray,
    part_map: Dict[int, str],
    min_area_px: int = 250,
    manual: bool = False,
) -> AlignmentResult:
    """Run full Phase 2 alignment pipeline and return the best warped CAD, mask, and local shifts."""
    set_deterministic(42)
    device = get_device()

    h_real, w_real = real_bgr.shape[:2]
    fg_mask = (mask_2d > 0).astype(np.uint8)
    contour_edges = _clean_mask_contour_edges(mask_2d)

    real_gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY)
    real_edges = _auto_canny(real_gray)
    real_dist_map = cv2.distanceTransform(1 - (real_edges > 0).astype(np.uint8), cv2.DIST_L2, 5)

    candidates: List[Tuple[np.ndarray, AlignmentMetrics]] = []

    # Candidate 0: Identity (only if same resolution)
    if cad_bgr.shape[:2] == real_bgr.shape[:2]:
        H_id = np.eye(3, dtype=np.float64)
        m_id = score_homography(H_id, contour_edges, fg_mask, real_dist_map, "identity")
        candidates.append((H_id, m_id))

    # Candidate (a): LoFTR + RANSAC (with SIFT fallback)
    if not manual:
        H_loftr, inliers = _align_loftr(cad_bgr, real_bgr, fg_mask, device)
        if _is_valid_homography(H_loftr, w_real, h_real):
            m_loftr = score_homography(H_loftr, contour_edges, fg_mask, real_dist_map, "LoFTR+RANSAC", inliers)
            candidates.append((H_loftr, m_loftr))
        else:
            H_sift, inliers_s = _align_sift(cad_bgr, real_bgr, fg_mask)
            if _is_valid_homography(H_sift, w_real, h_real):
                m_sift = score_homography(H_sift, contour_edges, fg_mask, real_dist_map, "SIFT+RANSAC", inliers_s)
                candidates.append((H_sift, m_sift))

        # Candidate (b1): ECC refinement on gradient maps starting from best so far
        best_so_far_H, _ = min(candidates, key=lambda x: x[1].score) if candidates else (np.eye(3), None)
        H_ecc = _align_ecc(cad_bgr, real_bgr, fg_mask, best_so_far_H)
        if _is_valid_homography(H_ecc, w_real, h_real):
            m_ecc = score_homography(H_ecc, contour_edges, fg_mask, real_dist_map, "ECC_refined")
            candidates.append((H_ecc, m_ecc))

        # Candidate (b2): Direct Chamfer-Powell refinement on clean mask contours
        best_so_far_H, _ = min(candidates, key=lambda x: x[1].score) if candidates else (np.eye(3), None)
        H_ch = _align_chamfer_powell(contour_edges, real_dist_map, best_so_far_H)
        if _is_valid_homography(H_ch, w_real, h_real):
            m_ch = score_homography(H_ch, contour_edges, fg_mask, real_dist_map, "Chamfer_refined")
            candidates.append((H_ch, m_ch))

    # Candidate (c): Manual 4-point fallback if requested or if auto failed badly
    best_H, best_m = min(candidates, key=lambda x: x[1].score) if candidates else (np.eye(3), None)
    if manual or best_m is None or best_m.chamfer_px > 60.0:
        if manual:
            H_man = _align_manual_4pt(cad_bgr, real_bgr)
            if _is_valid_homography(H_man, w_real, h_real):
                m_man = score_homography(H_man, contour_edges, fg_mask, real_dist_map, "manual_4pt")
                candidates.append((H_man, m_man))
                best_H, best_m = H_man, m_man

    if best_m is None:
        raise RuntimeError("All alignment methods failed.")

    warped_cad = cv2.warpPerspective(cad_bgr, best_H, (w_real, h_real), flags=cv2.INTER_LINEAR)
    warped_mask = cv2.warpPerspective(mask_2d, best_H, (w_real, h_real), flags=cv2.INTER_NEAREST)

    local_shifts = refine_parts_locally(warped_mask, real_dist_map, part_map, min_area_px=min_area_px)

    return AlignmentResult(
        homography=best_H,
        metrics=best_m,
        warped_cad_bgr=warped_cad,
        warped_mask=warped_mask,
        local_shifts=local_shifts,
    )


def save_alignment_overlay(
    real_bgr: np.ndarray,
    warped_cad_bgr: np.ndarray,
    warped_mask: np.ndarray,
    metrics: AlignmentMetrics,
    out_path: Path,
) -> None:
    """Save real photo with warped CAD part contours drawn in red for visual inspection."""
    cad_edges = _clean_mask_contour_edges(warped_mask)
    cad_edges_thick = cv2.dilate(cad_edges, np.ones((3, 3), np.uint8), iterations=1)
    overlay = real_bgr.copy()
    overlay[cad_edges_thick > 0] = (0, 0, 255)  # Red in BGR

    banner = (
        f"Method: {metrics.method} | Chamfer: {metrics.chamfer_px:.2f}px | "
        f"Overlap: {metrics.boundary_overlap * 100:.1f}% | Inliers: {metrics.inliers}"
    )
    cv2.rectangle(overlay, (12, 12), (min(overlay.shape[1] - 12, 1180), 64), (20, 20, 20), -1)
    cv2.putText(overlay, banner, (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Align CAD to real photo.")
    parser.add_argument("--case", type=Path, default=Path("."), help="Case directory")
    parser.add_argument("--real", type=Path, default=None, help="Real photo path")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--manual", action="store_true", help="Force manual 4-point alignment")
    args = parser.parse_args()

    files = discover_case_files(args.case, args.real)
    if files.default_real_path is None:
        raise FileNotFoundError("No real photo found in case directory.")

    part_map = load_part_map(files.json_path)
    mask_res = load_mask_unchanged(files.mask_path, expected_ids=set(part_map.keys()))
    cad_bgr = load_image_bgr(files.cad_path)
    real_bgr = load_image_bgr(files.default_real_path)

    res = align_case(cad_bgr, mask_res.mask_2d, real_bgr, part_map, manual=args.manual)

    case_label = args.case.name if args.case.name not in {"", "."} else "main"
    real_stem = files.default_real_path.stem
    overlay_path = args.out / f"align_{case_label}_{real_stem}_overlay.png"
    shifts_path = args.out / f"align_{case_label}_{real_stem}_shifts.json"

    save_alignment_overlay(real_bgr, res.warped_cad_bgr, res.warped_mask, res.metrics, overlay_path)

    payload = {
        "case": str(args.case),
        "real": str(files.default_real_path),
        "metrics": asdict(res.metrics),
        "homography": res.homography.tolist(),
        "local_shifts": [asdict(s) for s in res.local_shifts.values()],
    }
    with open(shifts_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[{case_label} / {real_stem}] Best: {res.metrics}")
    print(f"Saved overlay: {overlay_path}")
    print(f"Saved per-part shifts ({len(res.local_shifts)} parts): {shifts_path}")


if __name__ == "__main__":
    main()
