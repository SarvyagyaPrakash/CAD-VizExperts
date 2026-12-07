"""Phase 3: Present-vs-Absent Hypothesis Test and multi-evidence fusion.

Evidence signals per verifiable part:
  E1 Counterfactual test: compare real patch vs CAD-present and CAD-absent (inpainted)
     using DINOv2-small patch embeddings + HOG descriptors. Sign decides.
  E2 Contour & contrast test: CAD outline support on real Canny edges + interior-vs-ring contrast.
  E3 Sibling consensus: compare real-photo appearance against confident PRESENT siblings.
  E4 Optional local VLM check for uncertain parts only (--use-vlm, off by default).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.feature import hog

from src.alignment import PartLocalShift, _auto_canny
from src.device import get_device, set_deterministic


@dataclass
class PartEvidence:
    """Per-part evidence scores, final decision, and review flag."""

    stencil_value: int
    name: str
    area_px: int
    verifiable: bool
    e1_counterfactual: Optional[float]
    e1_dino_diff: Optional[float]
    e1_hog_diff: Optional[float]
    e2_contour_contrast: Optional[float]
    e3_sibling: Optional[float]
    e4_vlm: Optional[float]
    fused_score: float
    label: str  # PRESENT | ABSENT | NOT_VERIFIABLE
    confidence: float
    needs_human_review: bool
    reason: str


class DinoFeatureExtractor:
    """Lazy-loaded DINOv2-small feature extractor (free, open-source, no training)."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoImageProcessor, AutoModel

        model_id = "facebook/dinov2-small"
        self._processor = AutoImageProcessor.from_pretrained(model_id)
        self._model = AutoModel.from_pretrained(model_id).to(self.device).eval()

    def extract_masked_embedding(self, bgr_crop: np.ndarray, mask_crop: np.ndarray) -> np.ndarray:
        """Extract an L2-normalized DINOv2 embedding weighted toward the part mask."""
        self._ensure_loaded()
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        inputs = self._processor(images=pil_img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        with torch.no_grad():
            outputs = self._model(pixel_values=pixel_values)
            tokens = outputs.last_hidden_state[0]  # (1 + N_patches, D)
            cls_tok = tokens[0]
            patch_toks = tokens[1:]

            n_patches = patch_toks.shape[0]
            grid = int(round(np.sqrt(n_patches)))
            if grid * grid == n_patches:
                w_mask = cv2.resize(
                    mask_crop.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA
                ).reshape(-1)
                if w_mask.sum() > 0.05:
                    weights = torch.from_numpy(w_mask).to(self.device).unsqueeze(1)
                    pooled = (patch_toks * weights).sum(dim=0) / (weights.sum() + 1e-6)
                    feat = 0.65 * F.normalize(pooled, dim=0) + 0.35 * F.normalize(cls_tok, dim=0)
                else:
                    feat = F.normalize(cls_tok, dim=0)
            else:
                feat = F.normalize(cls_tok, dim=0)

            feat = F.normalize(feat, dim=0)
            return feat.detach().cpu().numpy().astype(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def _extract_hog(bgr_crop: np.ndarray) -> np.ndarray:
    """Compute lighting-invariant L2-normalized HOG descriptor on a 96x96 grayscale crop."""
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    vec = hog(
        resized,
        orientations=9,
        pixels_per_cell=(12, 12),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return vec.astype(np.float32)


def _sibling_stem(name: str) -> str:
    """Normalize part names like 'Bolts_M8_4' or 'hex nut ...1.019' to a shared family stem."""
    stem = re.sub(r"([._\-]\d+)+$", "", name.strip())
    return stem.lower()


def _padded_bbox(mask_bin: np.ndarray, img_shape: Tuple[int, int], pad_ratio: float = 0.45, min_pad: int = 28) -> Tuple[int, int, int, int]:
    """Compute a padded bounding box (x1, y1, x2, y2) around a binary part mask."""
    h, w = img_shape
    ys, xs = np.where(mask_bin > 0)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    pw = max(min_pad, int(round((x2 - x1) * pad_ratio)))
    ph = max(min_pad, int(round((y2 - y1) * pad_ratio)))
    return max(0, x1 - pw), max(0, y1 - ph), min(w, x2 + pw), min(h, y2 + ph)


def _compute_e2_contour_contrast(
    part_bin: np.ndarray,
    real_bgr: np.ndarray,
    real_dist_map: np.ndarray,
    real_grad_mag: np.ndarray,
    shift: Optional[PartLocalShift],
) -> float:
    """E2: Check CAD outline support in real edges + gradient along contour + ring contrast."""
    h, w = part_bin.shape
    contours, _ = cv2.findContours(part_bin, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return -0.5

    pts = np.vstack(contours).reshape(-1, 2).astype(np.float32)
    cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    dx = shift.dx if shift is not None else 0.0
    dy = shift.dy if shift is not None else 0.0
    sc = shift.scale if shift is not None else 1.0

    # Clamp extreme local shifts so missing parts don't wander onto unrelated edges
    dx = float(np.clip(dx, -8.0, 8.0))
    dy = float(np.clip(dy, -8.0, 8.0))

    px = np.round((pts[:, 0] - cx) * sc + cx + dx).astype(int)
    py = np.round((pts[:, 1] - cy) * sc + cy + dy).astype(int)
    valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    if np.sum(valid) < 10:
        return -0.5

    dists = real_dist_map[py[valid], px[valid]]
    edge_support = float(np.mean(dists <= 7.0))  # fraction of outline pixels near a real edge
    # Max gradient in a 3px neighborhood around contour points (handles faint silver-on-grey edges)
    grad_vals = real_grad_mag[py[valid], px[valid]]
    grad_support = float(np.mean(np.clip(grad_vals * 2.5, 0.0, 1.0)))

    # Contrast: intensity difference & texture inside part vs surrounding ring
    real_gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    x1, y1, x2, y2 = _padded_bbox(part_bin, (h, w), pad_ratio=0.5, min_pad=24)
    crop_mask = part_bin[y1:y2, x1:x2]
    crop_gray = real_gray[y1:y2, x1:x2]

    ring = cv2.dilate(crop_mask, np.ones((19, 19), np.uint8)) - cv2.dilate(
        crop_mask, np.ones((5, 5), np.uint8)
    )
    in_vals = crop_gray[crop_mask > 0]
    ring_vals = crop_gray[ring > 0]
    if len(in_vals) < 10 or len(ring_vals) < 10:
        contrast_score = 0.0
    else:
        mean_diff = abs(float(np.mean(in_vals)) - float(np.mean(ring_vals))) / 35.0
        std_in = float(np.std(in_vals)) / 22.0
        contrast_score = min(1.0, 0.5 * mean_diff + 0.5 * std_in)

    raw = 0.45 * edge_support + 0.25 * grad_support + 0.30 * contrast_score
    return float(np.clip((raw - 0.40) * 2.6, -1.0, 1.0))


def _vlm_check_part(real_crop: np.ndarray, part_name: str, device: torch.device) -> Optional[float]:
    """E4 (optional): Ask a local open-source VLM if the part is visible in the crop."""
    try:
        from transformers import pipeline

        pipe = pipeline("visual-question-answering", model="Salesforce/blip-vqa-base", device=0 if device.type == "mps" else -1)
        rgb = cv2.cvtColor(real_crop, cv2.COLOR_BGR2RGB)
        ans = pipe(image=Image.fromarray(rgb), question=f"Is there a {part_name.replace('_', ' ')} or bolt/nut/washer in the center of this image? Answer yes or no.")
        if ans and isinstance(ans, list):
            txt = str(ans[0].get("answer", "")).strip().lower()
            if "yes" in txt:
                return 0.6
            if "no" in txt:
                return -0.6
    except Exception:
        return None
    return None


def evaluate_parts(
    warped_cad_bgr: np.ndarray,
    warped_mask: np.ndarray,
    real_bgr: np.ndarray,
    part_map: Dict[int, str],
    local_shifts: Dict[int, PartLocalShift],
    min_area_px: int = 250,
    use_vlm: bool = False,
) -> List[PartEvidence]:
    """Run E1, E2, E3 (and optional E4) on all parts and fuse into final decisions."""
    set_deterministic(42)
    device = get_device()
    dino = DinoFeatureExtractor(device)

    h, w = real_bgr.shape[:2]
    real_gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(real_gray)
    real_edges = _auto_canny(clahe, sigma=0.40)
    real_dist_map = cv2.distanceTransform(1 - (real_edges > 0).astype(np.uint8), cv2.DIST_L2, 5)
    gx = cv2.Sobel(clahe.astype(np.float32) / 255.0, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(clahe.astype(np.float32) / 255.0, cv2.CV_32F, 0, 1, ksize=3)
    real_grad_mag = cv2.dilate(cv2.magnitude(gx, gy), np.ones((5, 5), np.float32))

    # First pass: compute E1 & E2 and cache real-photo features for E3 sibling consensus
    interim: Dict[int, dict] = {}
    results: List[PartEvidence] = []

    for sid, name in sorted(part_map.items()):
        part_bin = (warped_mask == sid).astype(np.uint8)
        area = int(part_bin.sum())
        if area == 0:
            results.append(
                PartEvidence(
                    stencil_value=sid, name=name, area_px=0, verifiable=False,
                    e1_counterfactual=None, e1_dino_diff=None, e1_hog_diff=None,
                    e2_contour_contrast=None, e3_sibling=None, e4_vlm=None,
                    fused_score=0.0, label="NOT_VERIFIABLE", confidence=0.0,
                    needs_human_review=False, reason="hidden in CAD view (0 px)",
                )
            )
            continue
        if area < min_area_px:
            results.append(
                PartEvidence(
                    stencil_value=sid, name=name, area_px=area, verifiable=False,
                    e1_counterfactual=None, e1_dino_diff=None, e1_hog_diff=None,
                    e2_contour_contrast=None, e3_sibling=None, e4_vlm=None,
                    fused_score=0.0, label="NOT_VERIFIABLE", confidence=0.0,
                    needs_human_review=False, reason=f"tiny area ({area} < {min_area_px} px)",
                )
            )
            continue

        x1, y1, x2, y2 = _padded_bbox(part_bin, (h, w))
        mask_crop = part_bin[y1:y2, x1:x2]
        present_crop = warped_cad_bgr[y1:y2, x1:x2]
        real_crop = real_bgr[y1:y2, x1:x2]

        # Build counterfactual ABSENT view by inpainting the part region from surrounding surface
        inpaint_mask = cv2.dilate(mask_crop, np.ones((11, 11), np.uint8), iterations=1)
        absent_crop = cv2.inpaint(present_crop, inpaint_mask, inpaintRadius=11, flags=cv2.INPAINT_TELEA)

        # E1: DINOv2 + HOG counterfactual comparison
        emb_real = dino.extract_masked_embedding(real_crop, mask_crop)
        emb_pres = dino.extract_masked_embedding(present_crop, mask_crop)
        emb_abs = dino.extract_masked_embedding(absent_crop, mask_crop)
        dino_diff = _cosine(emb_real, emb_pres) - _cosine(emb_real, emb_abs)

        hog_real = _extract_hog(real_crop)
        hog_pres = _extract_hog(present_crop)
        hog_abs = _extract_hog(absent_crop)
        hog_diff = _cosine(hog_real, hog_pres) - _cosine(hog_real, hog_abs)

        e1 = float(0.65 * dino_diff + 0.35 * hog_diff)

        # E2: Contour & contrast
        e2 = _compute_e2_contour_contrast(part_bin, real_bgr, real_dist_map, real_grad_mag, local_shifts.get(sid))

        interim[sid] = {
            "name": name,
            "area": area,
            "e1": e1,
            "dino_diff": float(dino_diff),
            "hog_diff": float(hog_diff),
            "e2": e2,
            "feat_real": np.concatenate([emb_real, hog_real / (np.linalg.norm(hog_real) + 1e-8)]),
            "real_crop": real_crop,
        }

    # E3: Group by sibling stem and compare against confident PRESENT references
    groups: Dict[str, List[int]] = {}
    for sid, info in interim.items():
        groups.setdefault(_sibling_stem(info["name"]), []).append(sid)

    e3_scores: Dict[int, Optional[float]] = {sid: None for sid in interim}
    for stem, sids in groups.items():
        if len(sids) < 2:
            continue
        refs = [s for s in sids if interim[s]["e1"] > 0.02 and interim[s]["e2"] > 0.25]
        if not refs:
            refs = [s for s in sids if interim[s]["e2"] > 0.45]
        if not refs:
            continue
        ref_feat = np.mean([interim[s]["feat_real"] for s in refs], axis=0)
        for s in sids:
            sim = _cosine(interim[s]["feat_real"], ref_feat)
            # Center around 0.56: >0.56 looks like confident siblings, <0.56 looks anomalous/missing
            e3_scores[s] = float(np.clip((sim - 0.56) * 3.0, -1.0, 1.0))

    # Final fusion per verifiable part
    for sid, info in sorted(interim.items()):
        e1 = info["e1"]
        e2 = info["e2"]
        e3 = e3_scores[sid]

        # Normalize E1 (typical range ~[-0.33, 0.33]) onto [-1, 1] for balanced fusion
        e1_norm = float(np.clip(e1 * 3.0, -1.0, 1.0))

        votes: List[Tuple[float, float]] = [(e1_norm, 0.35), (e2, 0.35)]
        if e3 is not None:
            votes.append((e3, 0.30))

        w_sum = sum(wt for _, wt in votes)
        fused = sum(val * wt for val, wt in votes) / w_sum

        e4: Optional[float] = None
        if use_vlm and (abs(fused) < 0.20 or (e1_norm * e2 < 0)):
            e4 = _vlm_check_part(info["real_crop"], info["name"], device)
            if e4 is not None:
                fused = 0.80 * fused + 0.20 * e4

        label = "PRESENT" if fused >= 0.0 else "ABSENT"
        confidence = float(np.clip(0.5 + 0.5 * abs(fused), 0.5, 0.99))

        disagree = (e1_norm > 0.05 and e2 < -0.10) or (e1_norm < -0.05 and e2 > 0.15)
        if e3 is not None and ((fused > 0 and e3 < -0.15) or (fused < 0 and e3 > 0.20)):
            disagree = True
        needs_review = bool(disagree or confidence < 0.58)

        results.append(
            PartEvidence(
                stencil_value=sid,
                name=info["name"],
                area_px=info["area"],
                verifiable=True,
                e1_counterfactual=round(e1, 4),
                e1_dino_diff=round(info["dino_diff"], 4),
                e1_hog_diff=round(info["hog_diff"], 4),
                e2_contour_contrast=round(e2, 4),
                e3_sibling=round(e3, 4) if e3 is not None else None,
                e4_vlm=round(e4, 4) if e4 is not None else None,
                fused_score=round(fused, 4),
                label=label,
                confidence=round(confidence, 4),
                needs_human_review=needs_review,
                reason="fused evidence",
            )
        )

    results.sort(key=lambda r: r.stencil_value)
    return results


def evidence_to_dicts(items: List[PartEvidence]) -> List[dict]:
    """Convert PartEvidence list to JSON-serializable dictionaries."""
    return [asdict(x) for x in items]
