# What We Did — Plain-Language Walkthrough (Interview Guide)

This document explains every phase of the project in simple terms: **what we did**, **why we did it**, **how it works**, and **what we observed on the real data**.

---

## Phase 0 — Project Setup
- **What we did:** Created a clean Python 3.11 virtual environment (`.venv/`), installed free open-source CV/ML libraries (`torch`, `kornia`, `transformers`, `opencv-python`, `scikit-image`, `scipy`), pinned exact versions in `requirements.txt`, and initialized `git` with a `.gitignore` that excludes raw images and generated outputs.
- **Why:** Reproducibility and clean engineering. On Apple Silicon (`arm64`), PyTorch automatically detects and uses `MPS` (GPU acceleration) with CPU fallback.

---

## Phase 1 — Data Audit (`src/io_utils.py`, `src/data_audit.py`)
- **What we did:** Inspected `0000.json`, `FG_00.png` (CAD render), `Mask_00_00.bmp` (part-ID mask), and `BG_00*.png` (real photos) without assuming anything.
- **Why:** The mask looks almost solid black to human eyes because part IDs are tiny numbers (`1..32` out of `255`). Also, OpenCV loads `.bmp` as BGR while PIL loads RGB, and different cases can use different JSON top-level keys (`"Mask_00_00.bmp"` in main vs `"0000_00.bmp"` in `TestCase2`).
- **What we found:**
  - In both cases, **Channel 2 (Red in BGR)** holds the `StencilValue` IDs (`0` = background, `1..32` = parts), while channels 0 and 1 are all `0`.
  - Main case images are `4032×3024`; `TestCase2` images are `2902×2176` (real and CAD match within each case).
  - Parts with `0 px` (hidden on the back of the box) or `< 250 px` (tiny slivers peeking through slots) are flagged `NOT_VERIFIABLE` so we don't guess on invisible parts (`21/32` verifiable in main, `13/32` in `TestCase2`).

---

## Phase 2 — CAD-to-Real Alignment (`src/alignment.py`)
- **What we did:** Built a multi-stage automatic alignment pipeline that warps the CAD render and part-ID mask into the real photo's coordinate frame, then refines each part locally `(dx, dy, scale)`.
- **Why:** Even when CAD and real photos have the same resolution, the real camera can be slightly shifted, scaled, or tilted (as in `TestCase2`).
- **How it works:**
  1. Tries **identity**, **(a) LoFTR + RANSAC** (with **SIFT** fallback), **(b1) ECC on Sobel gradient maps**, and **(b2) Chamfer-Powell optimization** on clean mask contours (plus a manual 4-point `--manual` fallback).
  2. Scores every candidate using **clean mask-contour Chamfer distance** and **boundary edge overlap** — avoiding surface-rust texture edges inside CAD nuts that would otherwise bias the score.
  3. Runs a local `±12 px` + scale `(0.96, 1.00, 1.04)` search per verifiable part and saves `(dx, dy, scale)` for Problem 2.
- **What we observed:**
  - On `main/BG_00.png`, `identity` won (`17.4%` contour overlap) because the CAD camera was already calibrated to `BG_00.png` (ECC drifted slightly due to the patterned bedsheet).
  - On `TestCase2/BG_00.png`, `ECC_refined` won (`52.8%` contour overlap vs `26.3%` for identity), tightly locking onto the box, center plate, and bolts.

---

## Phase 3 — Present-vs-Absent Hypothesis Test (`src/evidence.py`, `verify.py`)
- **What we did:** Instead of brittle pixel thresholding or training a YOLO model on tiny data, we built a **counterfactual hypothesis test** fused with geometry and sibling consensus:
  - **E1 (Counterfactual):** For each part, we create two CAD crops: `present` (CAD as-is) and `absent` (the part's mask region inpainted from the surrounding surface). We compare the real crop to both using `facebook/dinov2-small` masked patch embeddings + HOG descriptors. `sim(real, present) - sim(real, absent)` tells us which hypothesis the real photo looks closer to.
  - **E2 (Contour & Contrast):** Checks if the real photo has a matching edge outline (on CLAHE-enhanced edges + Sobel gradients) and visual contrast against the surrounding ring.
  - **E3 (Sibling Consensus):** Groups parts with the same family name (e.g. `Bolts_M8_1..4`, `hex_nut_1.017..028`), picks confident `PRESENT` siblings as references, and checks whether each sibling looks like them.
  - **E4 (Optional VLM):** Behind `--use-vlm` (off by default) for borderline parts.
- **Why combine E1 + E2 + E3?**
  - When a bolt is missing and leaves an **empty circular hole** (like `Bolts_M8_1` and `Bolts_M8_2` in `TestCase2`), `E1` alone can get fooled because an empty hole has circular edges just like a bolt, whereas the inpainted `absent` plate is completely flat. `E2` (low interior contrast/missing hex edges) and `E3` (doesn't look like the bottom two real bolts) catch it as `ABSENT`!
  - Whenever signals disagree or confidence is `< 0.58`, we honestly flag `needs_human_review = True` (`[?]`).

---

## Phase 4 — Visualization (`src/visualize.py`)
- **What we did:** Rendered side-by-side high-resolution composites (`Left: CAD`, `Right: Real`) with thick solid green outlines for `PRESENT` parts, thick **red dashed ghost outlines** for `ABSENT` parts, non-overlapping `name (confidence)` pills, a summary title bar, and a stacked `submission_sheet.png` across all 5 photos.

---

## Phase 5 & 6 — Evaluation Template & Robustness (`evaluate.py`, `src/robustness.py`)
- **Phase 5:** Built `evaluate.py` (accuracy, 2×2 confusion matrix, failure crops, and per-evidence ablation) and generated a `ground_truth.json` template. (Accuracy evaluation was skipped per user request.)
- **Phase 6:** Stress-tested `main/BG_00.png` and `TestCase2/BG_00.png` under 5 perturbations: `+20%` brightness, `-20%` darkness, `(10, -8) px` shift, `+2.0°` rotation, and `7×7` Gaussian blur.
  - **Result:** `90.5%–95.2%` decision stability on `main` and `92.3%–100.0%` on `TestCase2`. All confident parts were `100%` stable; only already-borderline `[?]` parts near `0.50` confidence ever flipped.

---

## Phase 7 — Problem 2 Architecture (`docs/PS2_architecture.md`)
- **What we did:** Designed how to extend this exact pipeline to verify **part location (mm)** and **dimensions (%)** by reusing global alignment `H` and per-part local shifts `(dx, dy, scale)`, estimating 6-DoF pose via `solvePnP`, converting pixels to millimeters using a known CAD dimension, and checking against engineering tolerances.
