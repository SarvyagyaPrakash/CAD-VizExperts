"""Build a razor-sharp, true-vector, monochrome 16:9 PPT-style submission.pdf under 1 MB using fpdf2.

All text, underlines, borders, and the Page 4 flowchart are true PDF vectors
(zero pixelation at any zoom), while embedded verification photos are stored
directly as compressed JPEG streams so total file size stays strictly < 1 MB.
"""

from __future__ import annotations

import glob
import math
from pathlib import Path
from typing import Tuple

from fpdf import FPDF
from PIL import Image

# Standard 16:9 PowerPoint widescreen slide dimensions in mm (13.333" x 7.5")
SLIDE_W = 338.67
SLIDE_H = 190.50


def _find_fonts() -> Tuple[str, str]:
    """Locate Yarelli font if installed, otherwise fall back to formal Times New Roman."""
    search_dirs = [
        str(Path.home() / "Library/Fonts"),
        "/Library/Fonts",
        "/System/Library/Fonts",
    ]
    for d in search_dirs:
        matches = sorted(glob.glob(f"{d}/**/*[Yy]arell*.[ot]tf", recursive=True))
        if matches:
            reg = matches[0]
            bold_m = [m for m in matches if "bold" in Path(m).stem.lower()]
            return reg, (bold_m[0] if bold_m else reg)

    reg = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
    bold = "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"
    if Path(reg).exists():
        return reg, (bold if Path(bold).exists() else reg)

    arial = "/System/Library/Fonts/Supplemental/Arial.ttf"
    arial_b = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
    return arial, (arial_b if Path(arial_b).exists() else arial)


def _save_jpeg(src_path: Path, dst_path: Path, max_w: int, quality: int) -> Tuple[int, int]:
    """Resize image to max_w (preserving aspect ratio) and save as optimized JPEG."""
    im = Image.open(src_path).convert("RGB")
    w, h = im.size
    if w > max_w:
        nh = int(round(h * (max_w / float(w))))
        im = im.resize((max_w, nh), Image.Resampling.LANCZOS)
    im.save(dst_path, "JPEG", quality=quality, optimize=True)
    return im.size


def _add_slide_chrome(pdf: FPDF, slide_num: int, total: int = 4) -> None:
    pdf.set_draw_color(0, 0, 0)
    pdf.set_text_color(0, 0, 0)
    pdf.set_line_width(0.6)
    pdf.line(12, 7, SLIDE_W - 12, 7)
    pdf.set_line_width(0.4)
    pdf.line(12, SLIDE_H - 12, SLIDE_W - 12, SLIDE_H - 12)
    pdf.set_font("MainFont", "", 10)
    pdf.set_xy(12, SLIDE_H - 10)
    pdf.cell(200, 6, "VizExperts AI Developer Intern Assignment  |  CAD-to-Real Verification")
    pdf.set_xy(SLIDE_W - 42, SLIDE_H - 10)
    pdf.cell(30, 6, f"{slide_num} / {total}", align="R")


def _draw_arrow(pdf: FPDF, x1: float, y1: float, x2: float, y2: float) -> None:
    """Draw a crisp black vector line with a solid triangular arrowhead."""
    pdf.set_draw_color(0, 0, 0)
    pdf.set_fill_color(0, 0, 0)
    pdf.set_line_width(0.55)
    pdf.line(x1, y1, x2, y2)
    ang = math.atan2(y2 - y1, x2 - x1)
    head = 2.8
    spread = 0.42
    p1 = (x2 - head * math.cos(ang - spread), y2 - head * math.sin(ang - spread))
    p2 = (x2 - head * math.cos(ang + spread), y2 - head * math.sin(ang + spread))
    pdf.polygon([(x2, y2), p1, p2], style="F")


def _fit_image_in_box(
    pdf: FPDF, img_path: Path, img_size: Tuple[int, int], bx: float, by: float, bw: float, bh: float
) -> Tuple[float, float, float, float]:
    iw, ih = img_size
    scale = min(bw / float(iw), bh / float(ih))
    dw, dh = iw * scale, ih * scale
    ox = bx + (bw - dw) / 2.0
    oy = by + (bh - dh) / 2.0
    pdf.image(str(img_path), x=ox, y=oy, w=dw, h=dh)
    pdf.set_draw_color(0, 0, 0)
    pdf.set_line_width(0.35)
    pdf.rect(ox, oy, dw, dh)
    return ox, oy, dw, dh


def build_pdf(out_pdf: Path = Path("submission.pdf")) -> None:
    reg_font, bold_font = _find_fonts()
    print(f"Using vector font: {reg_font}")

    tmp_dir = Path("outputs/_pdf_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Try high-res settings first; step down only if needed to stay < 1 MB
    presets = [
        (1550, 2300, 84),
        (1350, 2000, 80),
        (1150, 1700, 76),
    ]

    for grid_w, full_w, q in presets:
        pdf = FPDF(orientation="L", unit="mm", format=(SLIDE_H, SLIDE_W))
        pdf.set_auto_page_break(False)
        pdf.add_font("MainFont", "", reg_font)
        pdf.add_font("MainFont", "B", bold_font)

        # ---------------- SLIDE 1 ----------------
        pdf.add_page()
        _add_slide_chrome(pdf, 1)
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("MainFont", "BU", 26)
        pdf.set_xy(20, 24)
        pdf.cell(SLIDE_W - 40, 14, "VizExperts AI Developer Intern - CAD Part Verification")

        pdf.set_font("MainFont", "", 15)
        pdf.set_xy(20, 44)
        pdf.cell(SLIDE_W - 40, 10, "Author: Sarvyagya Prakash")

        pdf.set_draw_color(0, 0, 0)
        pdf.set_line_width(0.55)
        pdf.rect(20, 62, SLIDE_W - 40, 56)

        pdf.set_font("MainFont", "BU", 15)
        pdf.set_xy(26, 67)
        pdf.cell(100, 9, "Methodology Summary")

        pdf.set_font("MainFont", "", 13.5)
        summary = (
            "1. Align the CAD render and part-ID mask to the real photo using LoFTR / ECC / Chamfer optimization.\n"
            "2. Run a counterfactual Present-vs-Absent test (CAD-present vs inpainted CAD-absent) with DINOv2 + HOG,\n"
            "   fused with edge contour/contrast checks and sibling consensus to classify every part."
        )
        pdf.set_xy(26, 80)
        pdf.multi_cell(SLIDE_W - 52, 8.5, summary)

        pdf.set_font("MainFont", "BU", 15)
        pdf.set_xy(20, 130)
        pdf.cell(100, 9, "Code Repository")
        pdf.set_font("MainFont", "", 14)
        pdf.set_xy(20, 141)
        pdf.cell(200, 9, "https://github.com/SarvyagyaPrakash/CAD-VizExperts")

        # ---------------- SLIDE 2 ----------------
        pdf.add_page()
        _add_slide_chrome(pdf, 2)
        pdf.set_font("MainFont", "BU", 18)
        pdf.set_xy(12, 11)
        pdf.cell(110, 9, "Main Case Results (4 Real Photos)")

        pdf.set_font("MainFont", "", 11.5)
        pdf.set_xy(128, 12)
        pdf.cell(
            SLIDE_W - 140,
            8,
            "Legend:  Green Outline = Present   |   Red Dashed Outline = Absent   |   [?] = Needs Review",
            align="R",
        )

        items = [
            ("BG_00.png (Baseline)", Path("outputs/verify_main_BG_00.png")),
            ("BG_00_TestImage.png (Top-Right Removed)", Path("outputs/verify_main_BG_00_TestImage.png")),
            ("BG_00_TestImage2.png (Modified Top-Right)", Path("outputs/verify_main_BG_00_TestImage2.png")),
            ("BG_00_TestImage3.png (Top-Left Nut Removed)", Path("outputs/verify_main_BG_00_TestImage3.png")),
        ]
        cells = [(12, 23, 154, 71), (172.67, 23, 154, 71), (12, 102, 154, 71), (172.67, 102, 154, 71)]
        for idx, ((cap, src_p), (bx, by, bw, bh)) in enumerate(zip(items, cells)):
            jp = tmp_dir / f"main_{idx}.jpg"
            sz = _save_jpeg(src_p, jp, max_w=grid_w, quality=q)
            ox, oy, dw, dh = _fit_image_in_box(pdf, jp, sz, bx, by, bw, bh - 6)
            pdf.set_font("MainFont", "B", 10.5)
            pdf.set_xy(ox, oy + dh + 1)
            pdf.cell(dw, 5, cap)

        # ---------------- SLIDE 3 ----------------
        pdf.add_page()
        _add_slide_chrome(pdf, 3)
        pdf.set_font("MainFont", "BU", 18)
        pdf.set_xy(12, 11)
        pdf.cell(150, 9, "TestCase2 Results (Side View Verification)")

        pdf.set_font("MainFont", "", 12)
        pdf.set_xy(12, 21)
        pdf.cell(
            SLIDE_W - 24,
            7,
            "Missing top bolts (Bolts_M8_1, Bolts_M8_2) are flagged ABSENT (red dashed); present bolts & plate are GREEN.",
        )

        jp3 = tmp_dir / "tc2.jpg"
        sz3 = _save_jpeg(Path("outputs/verify_TestCase2_BG_00.png"), jp3, max_w=full_w, quality=q)
        _fit_image_in_box(pdf, jp3, sz3, 12, 30, SLIDE_W - 24, SLIDE_H - 45)

        # ---------------- SLIDE 4 ----------------
        pdf.add_page()
        _add_slide_chrome(pdf, 4)
        pdf.set_font("MainFont", "BU", 18)
        pdf.set_xy(12, 11)
        pdf.cell(220, 9, "Problem 2: Architecture for Part Location & Dimension Verification")

        def flow_box(x: float, y: float, w: float, h: float, text: str) -> None:
            pdf.set_draw_color(0, 0, 0)
            pdf.set_line_width(0.55)
            pdf.rect(x, y, w, h)
            pdf.set_font("MainFont", "B", 11)
            lines = text.split("\n")
            line_h = 5.5
            start_y = y + (h - len(lines) * line_h) / 2.0
            for li, ln in enumerate(lines):
                pdf.set_xy(x + 2, start_y + li * line_h)
                pdf.cell(w - 4, line_h, ln, align="C")

        flow_box(14, 24, 88, 17, "Inputs: CAD Render, Part Mask,\nReal Photo, Known CAD Dimensions (mm)")
        flow_box(14, 48, 88, 17, "Global Alignment (LoFTR / ECC / Chamfer)\n+ Per-Part Local Shifts (dx, dy, scale)")
        flow_box(14, 72, 88, 17, "Presence Verification (E1 + E2 + E3)\nFilter to PRESENT Parts")

        flow_box(122, 48, 90, 17, "6-DoF Pose Estimation (cv2.solvePnPRansac)\nfrom Reliable Corners / High-Conf Parts")
        flow_box(122, 72, 90, 17, "Reproject 3D CAD Bounds into Photo\n+ Compute Pixel-to-mm Scale Reference")

        flow_box(232, 59, 92, 20, "Compare Position Error (mm)\n& Size Ratio (%) vs Tolerances\n-> Output PASS / FAIL + Deviations")

        _draw_arrow(pdf, 58, 41, 58, 47.5)
        _draw_arrow(pdf, 58, 65, 58, 71.5)
        _draw_arrow(pdf, 102, 56.5, 121.5, 56.5)
        _draw_arrow(pdf, 102, 80.5, 121.5, 80.5)
        _draw_arrow(pdf, 167, 65, 167, 71.5)
        _draw_arrow(pdf, 212, 56.5, 231.5, 65.5)
        _draw_arrow(pdf, 212, 80.5, 231.5, 72.5)

        # Formal bullet box
        pdf.set_line_width(0.45)
        pdf.rect(14, 98, SLIDE_W - 28, 76)
        bullets = [
            ("Reuse Existing Signals:", "Global homography H and per-part local shifts (dx, dy, scale) from Phase 2 directly measure pixel offsets."),
            ("6-DoF Pose (PnP):", "Use high-confidence PRESENT corners/bolts with known 3D CAD coordinates in cv2.solvePnPRansac."),
            ("Metric Scale:", "Convert pixels to millimeters using a known CAD reference dimension (e.g., box width or bolt-to-bolt pitch)."),
            ("Pass / Fail Output:", "Flag FAIL if radial position error (mm) or size ratio (%) exceeds engineering tolerances."),
            ("Limitations:", "Single RGB view misses occluded sides; uncalibrated focal length mixes depth/scale; shadows blur edges."),
            ("Improvements:", "Checkerboard camera calibration, multi-view triangulation, and RGB-D depth sensors for 3D ICP."),
        ]
        by = 103.5
        for title, desc in bullets:
            pdf.set_font("MainFont", "B", 11.5)
            pdf.set_xy(20, by)
            pdf.cell(52, 6, f"-  {title}")
            pdf.set_font("MainFont", "", 11.5)
            pdf.set_xy(74, by)
            pdf.cell(SLIDE_W - 92, 6, desc)
            by += 11.2

        pdf.output(str(out_pdf))
        size_bytes = out_pdf.stat().st_size
        print(f"Built vector+JPEG PDF ({grid_w}px/{full_w}px, q={q}): {size_bytes:,} bytes ({size_bytes / 1024:.1f} KB)")
        if size_bytes < 1_000_000:
            break


if __name__ == "__main__":
    build_pdf()
