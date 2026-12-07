# Problem 2 Architecture: Part Location & Dimension Verification

## 1. Goal & How It Extends Problem 1

In Problem 1, we answered **"Is each CAD part present or absent?"** by aligning the CAD render (`FG_00.png`) and part-ID mask (`Mask_00_00.bmp`) to the real photo (`BG_00.png`), then running per-part local contour refinement (`dx`, `dy`, `scale`) and a Present-vs-Absent hypothesis test.

In **Problem 2**, we extend that exact same pipeline to answer **"For every PRESENT part, is it in the right location and is it the right size (within tolerance)?"**

Instead of building a separate system, we **reuse**:
1. **Global Alignment (`H`)** from Phase 2 (LoFTR/SIFT + ECC + Chamfer refinement).
2. **Presence Decisions** from Phase 3 (only `PRESENT` parts are measured for position and size).
3. **Per-Part Local Refinements (`dx`, `dy`, `scale`)** already computed in Phase 2 (`align_*_shifts.json`) — these directly measure how far a real part shifted or scaled relative to where CAD expected it!

---

## 2. High-Level Pipeline Architecture

```mermaid
flowchart TD
    A["Inputs: CAD Render, Part Mask, Part JSON, Real Photo, Known CAD Dimensions"] --> B["Phase 2: Global Alignment (LoFTR / ECC / Chamfer)"]
    B --> C["Phase 3: Presence Check (E1 + E2 + E3)"]
    C --> D{"Part PRESENT?"}
    D -- "No (ABSENT / Tiny)" --> E["Skip Dimensional Check"]
    D -- "Yes" --> F["Reuse Per-Part Local Shift (dx, dy, scale)"]
    B --> G["Select Reliable Anchors (Box Corners / High-Conf Parts)"]
    G --> H["Estimate 6-DoF Object Pose via PnP (cv2.solvePnP)"]
    H --> I["Reproject 3D CAD Part Centers & Bounds into Real Photo"]
    I --> J["Compute Pixel-to-mm Scale from Known CAD Reference Dimension"]
    F --> K["Measure Real Part Center & Bounding Size vs Reprojected CAD"]
    J --> K
    K --> L["Compare Position Error (mm) & Size Ratio (%) Against Tolerances"]
    L --> M["Output PASS / FAIL + Signed Deviations (dx_mm, dy_mm, size_err_%)"]
```

---

## 3. Step-by-Step Design

### Step 1: 6-DoF Pose Estimation (PnP)
A 2D homography (`H`) works well on a single flat face (like the front plate), but a real 3D box has depth and perspective foreshortening.
- **Anchor Selection:** Pick reliable, high-confidence `PRESENT` landmarks — either the outer box/plate corners or high-confidence fasteners (`conf >= 0.75`) whose 3D coordinates `(X_i, Y_i, Z_i)` are known from the CAD model.
- **2D–3D Correspondence:** Map each anchor's CAD 2D pixel to the real photo using the global alignment `H` plus its local refinement `(dx_i, dy_i)`.
- **Solve PnP:** Run `cv2.solvePnPRansac` using camera intrinsics `K` (from EXIF/calibration or approximated from image sensor size + focal length) to recover rotation `R` and translation `t`.

### Step 2: CAD Reprojection & Pixel-to-Millimeter Scale
- **Reprojection:** Project every CAD part's 3D bounding box and centroid `(X, Y, Z)` into the real photo via `(R, t, K)`. This accounts for perspective tilt across the face.
- **Real-World Scale Reference:** Pick one known physical dimension on the CAD assembly — for example, the outer width of the box (`W_cad_mm`) or the known center-to-center spacing between two anchor bolts (`D_cad_mm`).
- **Local Pixel-to-mm Conversion:** At the part's depth `Z_part` (from `R, t`), compute the local scale factor:
  - `mm_per_px = D_cad_mm / D_real_px` (or directly `Z_part / f_px` from calibrated intrinsics).

### Step 3: Measuring Position Error & Size Deviation
For each `PRESENT` part:
1. **Position Error:**
   - The local edge-matching search from Phase 2 already gives `(dx, dy)` in pixels between the CAD-projected contour and the real part contour.
   - Convert to millimeters: `err_x_mm = dx * mm_per_px`, `err_y_mm = dy * mm_per_px`, and radial error `pos_err_mm = sqrt(err_x_mm^2 + err_y_mm^2)`.
2. **Size / Dimension Ratio:**
   - Compare the fitted real-part contour size (from Phase 2 local `scale` and fitted bounding box / diameter) against the reprojected CAD mask size:
     - `size_ratio = real_extent_px / cad_projected_extent_px` (equivalently `scale` from local refinement).
     - `size_err_pct = (size_ratio - 1.0) * 100%`.

### Step 4: Tolerance Check & Pass/Fail Output
Compare each measurement against engineering tolerances (e.g. `±2.0 mm` position, `±5%` dimension):
- **PASS:** `pos_err_mm <= tol_pos_mm` AND `abs(size_err_pct) <= tol_size_pct`
- **FAIL:** Otherwise, report the exact signed deviation (`+3.4 mm right`, `-8.2% undersized`) and flag for inspection.

---

## 4. Limitations (Single RGB Photo)

1. **Single View & Occlusion:** A single photo only sees one side of the assembly; hidden or back-facing parts (`0 px` or tiny slivers) cannot be measured.
2. **Perspective & Out-of-Plane Depth Ambiguity:** Without calibrated camera intrinsics `K`, focal length must be guessed, which mixes distance (`Z`) with object scale. A homography only models a single plane accurately; parts sticking out in `Z` (tall bolt heads) shift slightly differently from the flat plate (parallax).
3. **Edge Blur & Lighting Shadows:** Cast shadows can shift a Canny edge by 2–4 px, adding noise to sub-millimeter measurements.

---

## 5. Practical Improvements for Production

1. **Camera Calibration (Checkerboard / CharuCo):** Pre-calibrate `K` and lens distortion (`distCoeffs`) once per camera setup so `solvePnP` gives true metric pose without focal-length guessing.
2. **Multi-View Inspection:** Capture 2–4 calibrated views around the box and triangulate 3D part centers across views — eliminates single-view occlusion and resolves depth ambiguity.
3. **Depth / RGB-D Camera (e.g. RealSense / LiDAR):** Directly measures `Z` at every pixel, turning 2D contour alignment into 3D ICP (`CAD mesh <-> point cloud`) for true 3D position and size verification.
