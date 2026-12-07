# CAD-to-Real Part Presence Verification

Automated, training-free computer-vision pipeline that checks whether every part in a CAD assembly is **PRESENT** or **ABSENT** in a real-world photograph, then renders a side-by-side visual inspection report.

- **100% free & open-source** (PyTorch MPS/CPU, Kornia LoFTR, HuggingFace DINOv2-small, OpenCV, scikit-image)
- **Generic CLI** — no hard-coded paths, part names, pixel IDs, or coordinates
- **Deterministic** — fixed seeds (`42`) across Python, NumPy, and PyTorch

---

## Run in One Command

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python verify.py --case . --real BG_00.png
```

Run on another case folder or photo:

```bash
python verify.py --case TestCase2 --real TestCase2/BG_00.png
```

Optional flags:
- `--min-area 250` — minimum CAD mask pixel area to treat a part as verifiable (smaller parts are flagged `NOT_VERIFIABLE`)
- `--use-vlm` — run an optional local open-source VLM (`Salesforce/blip-vqa-base`) on uncertain parts only (off by default)
- `--manual` — force interactive 4-point click alignment if automatic alignment fails

Other scripts:
- `python -m src.data_audit --case . --label main` — inspect JSON, mask channel IDs, resolutions, and save colored mask image
- `python -m src.robustness --case . --real BG_00.png` — test brightness/contrast jitter, shifts, rotations, and blur
- `python evaluate.py` — evaluate against `ground_truth.json` and run per-evidence ablation

---

## How the Method Works (Simply Explained)

1. **Mask & Data Audit (`src/io_utils.py`, `src/data_audit.py`)**  
   Reads the part-ID mask unchanged (`cv2.IMREAD_UNCHANGED`), inspects `np.unique` per channel to automatically find which channel holds the `StencilValue` IDs (no BGR/RGB guessing), and flags `0 px` or tiny (`< 250 px`) parts as `NOT_VERIFIABLE`.

2. **CAD-to-Real Alignment (`src/alignment.py`)**  
   Warps the CAD render and mask into the real photo's frame. Tries `(a)` pretrained **LoFTR + RANSAC** (with **SIFT** fallback), `(b1)` **ECC** on Sobel gradient maps, and `(b2)` **direct Chamfer-Powell** on clean mask contours, scoring each with Chamfer distance + boundary edge overlap and keeping the best. Then runs per-part local `(dx, dy, scale)` refinement.

3. **Present-vs-Absent Hypothesis Test (`src/evidence.py`)**  
   For every verifiable part, combines three independent signals:
   - **E1 (Counterfactual Test):** Builds a CAD-present crop and an inpainted CAD-absent crop, then compares the real photo crop to both using `facebook/dinov2-small` masked patch embeddings + HOG descriptors (`sim(real, present) - sim(real, absent)`).
   - **E2 (Contour & Contrast Test):** Checks whether the real photo has a matching edge outline (on CLAHE-enhanced Canny + Sobel gradients) and interior-vs-ring contrast.
   - **E3 (Sibling Consensus):** Groups parts of the same type (e.g. `Bolts_M8_1..4`, `hex nut ...1.017..028`) and checks whether each part looks like the confident `PRESENT` siblings.

   Fuses `(E1, E2, E3)` into a final label (`PRESENT` / `ABSENT`), confidence (`0–1`), and a `needs_human_review` flag (`[?]`) whenever evidence disagrees.

4. **Visualization (`src/visualize.py`)**  
   Saves a high-resolution composite PNG (`outputs/verify_<case>_<photo>.png`) with solid **green** outlines on found parts and **red dashed ghost outlines** on missing parts, plus `report_<case>_<photo>.json`.

---

## Sample Outputs

After running `verify.py` on all 5 real photos, outputs are written to `outputs/`:
- `outputs/verify_main_BG_00.png` — main front view (`BG_00.png`)
- `outputs/verify_main_BG_00_TestImage.png` — catches missing top-right washer & nut (`large_washer_1`, `hex_nut_1.021`)
- `outputs/verify_main_BG_00_TestImage3.png` — catches missing top-left nut (`hex_nut_1.017`)
- `outputs/verify_TestCase2_BG_00.png` — catches missing top two bolts (`Bolts_M8_1`, `Bolts_M8_2`)
- `outputs/submission_sheet.png` — all 5 cases stacked into one high-resolution sheet

---

## Limitations & Problem 2 Extension

- **Tiny / occluded parts:** Parts `< 250 px` or hidden behind the box (`0 px`) cannot be verified from a single view.
- **Unmodeled real parts:** Parts present in the real photo that were never in the CAD model/mask (e.g., an extra nut on the inside-left wall of `BG_00.png`) are outside the CAD-mask check.
- **Low-contrast metal-on-metal washers:** Silver washers on a grey plate can have weak edges under shadow and are honestly flagged `[?] Needs Review`.

For extending this pipeline to **check part location (mm) and dimensions (%)**, see [docs/PS2_architecture.md](docs/PS2_architecture.md).  
For a plain-English, phase-by-phase walkthrough of the entire project, see [WHAT_WE_DID.md](WHAT_WE_DID.md).
