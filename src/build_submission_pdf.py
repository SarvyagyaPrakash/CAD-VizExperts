"""Build a formal, monochrome (black-on-white), 16:9 PPT-style submission.pdf under 1 MB."""

from __future__ import annotations

import glob
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)


def _find_font_path(bold: bool = False) -> str | None:
    """Prefer Yarelli if installed; otherwise fall back to formal Times New Roman."""
    search_dirs = [
        str(Path.home() / "Library/Fonts"),
        "/Library/Fonts",
        "/System/Library/Fonts",
    ]
    for d in search_dirs:
        matches = sorted(glob.glob(f"{d}/**/*[Yy]arell*.[ot]tf", recursive=True))
        if matches:
            if bold:
                bold_m = [m for m in matches if "bold" in Path(m).stem.lower()]
                if bold_m:
                    return bold_m[0]
            return matches[0]

    fallbacks = (
        ["/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]
        if bold
        else ["/System/Library/Fonts/Supplemental/Times New Roman.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"]
    )
    for p in fallbacks:
        if Path(p).exists():
            return p
    return None


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    p = _find_font_path(bold=bold)
    if p:
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _draw_underlined_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    underline_width: int = 3,
    offset_y: int = 6,
) -> None:
    draw.text(xy, text, fill=BLACK, font=font)
    bbox = draw.textbbox(xy, text, font=font)
    uy = bbox[3] + offset_y
    draw.line([(bbox[0], uy), (bbox[2], uy)], fill=BLACK, width=underline_width)


def _add_slide_chrome(draw: ImageDraw.ImageDraw, width: int, height: int, slide_num: int, total: int = 4) -> None:
    """Draw formal black header/footer rules and slide number."""
    draw.line([(60, 28), (width - 60, 28)], fill=BLACK, width=3)
    draw.line([(60, height - 56), (width - 60, height - 56)], fill=BLACK, width=2)
    f_foot = _load_font(20, bold=False)
    draw.text((60, height - 44), "VizExperts AI Developer Intern Assignment  |  CAD-to-Real Verification", fill=BLACK, font=f_foot)
    s_txt = f"{slide_num} / {total}"
    sb = draw.textbbox((0, 0), s_txt, font=f_foot)
    draw.text((width - 60 - (sb[2] - sb[0]), height - 44), s_txt, fill=BLACK, font=f_foot)


def _fit_image(img_path: Path, max_w: int, max_h: int) -> Image.Image:
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    scale = min(max_w / float(w), max_h / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return im.resize((nw, nh), Image.Resampling.LANCZOS)


def _make_slide1(width: int = 1920, height: int = 1080) -> Image.Image:
    """Slide 1: Formal title, author, 3-line summary, and repository link."""
    page = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(page)
    _add_slide_chrome(draw, width, height, 1)

    f_title = _load_font(60, bold=True)
    f_author = _load_font(34, bold=False)
    f_hdr = _load_font(32, bold=True)
    f_body = _load_font(29, bold=False)

    y = 125
    _draw_underlined_text(draw, (110, y), "VizExperts AI Developer Intern - CAD Part Verification", f_title, underline_width=4, offset_y=10)
    y += 115
    draw.text((110, y), "Author: Sarvyagya Prakash", fill=BLACK, font=f_author)
    y += 95

    # Formal bordered abstract box
    draw.rectangle([(110, y), (width - 110, y + 310)], outline=BLACK, width=3)
    _draw_underlined_text(draw, (145, y + 30), "Methodology Summary", f_hdr, underline_width=2, offset_y=5)
    summary_lines = [
        "1. Align the CAD render and part-ID mask to the real photo using LoFTR/ECC/Chamfer optimization.",
        "2. Run a counterfactual Present-vs-Absent test (CAD-present vs inpainted CAD-absent) with DINOv2 + HOG,",
        "   fused with edge contour/contrast checks and sibling consensus to classify every part.",
    ]
    sy = y + 95
    for line in summary_lines:
        draw.text((145, sy), line, fill=BLACK, font=f_body)
        sy += 56

    y += 375
    _draw_underlined_text(draw, (110, y), "Code Repository", f_hdr, underline_width=2, offset_y=5)
    draw.text((110, y + 56), "https://github.com/SarvyagyaPrakash/CAD-VizExperts", fill=BLACK, font=f_body)
    return page


def _make_slide2(width: int = 1920, height: int = 1080) -> Image.Image:
    """Slide 2: Main case outputs (4 real photos) + monochrome legend."""
    page = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(page)
    _add_slide_chrome(draw, width, height, 2)

    f_hdr = _load_font(36, bold=True)
    f_leg = _load_font(24, bold=False)
    f_cap = _load_font(22, bold=True)

    _draw_underlined_text(draw, (60, 48), "Main Case Results (4 Real Photos)", f_hdr, underline_width=3, offset_y=6)
    draw.text((740, 56), "Legend:  Green Outline = Present   |   Red Dashed Outline = Absent   |   [?] = Needs Review", fill=BLACK, font=f_leg)

    items = [
        ("BG_00.png (Baseline)", Path("outputs/verify_main_BG_00.png")),
        ("BG_00_TestImage.png (Top-Right Removed)", Path("outputs/verify_main_BG_00_TestImage.png")),
        ("BG_00_TestImage2.png (Modified Top-Right)", Path("outputs/verify_main_BG_00_TestImage2.png")),
        ("BG_00_TestImage3.png (Top-Left Nut Removed)", Path("outputs/verify_main_BG_00_TestImage3.png")),
    ]
    cell_w, cell_h = 875, 410
    positions = [(60, 120), (985, 120), (60, 575), (985, 575)]
    for (cap, p), (px, py) in zip(items, positions):
        im = _fit_image(p, cell_w, cell_h)
        ox = px + (cell_w - im.size[0]) // 2
        page.paste(im, (ox, py))
        draw.rectangle([(ox, py), (ox + im.size[0], py + im.size[1])], outline=BLACK, width=2)
        draw.text((ox, py + im.size[1] + 6), cap, fill=BLACK, font=f_cap)
    return page


def _make_slide3(width: int = 1920, height: int = 1080) -> Image.Image:
    """Slide 3: TestCase2 output."""
    page = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(page)
    _add_slide_chrome(draw, width, height, 3)

    f_hdr = _load_font(38, bold=True)
    f_sub = _load_font(26, bold=False)

    _draw_underlined_text(draw, (60, 48), "TestCase2 Results (Side View Verification)", f_hdr, underline_width=3, offset_y=6)
    draw.text((60, 108), "Missing top bolts (Bolts_M8_1, Bolts_M8_2) are flagged ABSENT (red dashed); present bolts & plate are GREEN.", fill=BLACK, font=f_sub)

    im = _fit_image(Path("outputs/verify_TestCase2_BG_00.png"), width - 120, height - 245)
    ox = (width - im.size[0]) // 2
    oy = 160 + (height - 245 - im.size[1]) // 2
    page.paste(im, (ox, oy))
    draw.rectangle([(ox, oy), (ox + im.size[0], oy + im.size[1])], outline=BLACK, width=2)
    return page


def _make_slide4(width: int = 1920, height: int = 1080) -> Image.Image:
    """Slide 4: Formal black-and-white Problem 2 architecture flowchart + bullets."""
    font_path = _find_font_path(bold=False)
    if font_path:
        matplotlib.rcParams["font.family"] = "sans-serif"
        from matplotlib import font_manager
        font_manager.fontManager.addfont(font_path)
        prop = font_manager.FontProperties(fname=font_path)
        matplotlib.rcParams["font.family"] = prop.get_name()

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1920)
    ax.set_ylim(0, 1080)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Header & footer lines
    ax.plot([60, 1860], [1052, 1052], color="black", linewidth=2.5)
    ax.plot([60, 1860], [56, 56], color="black", linewidth=1.8)
    ax.text(60, 24, "VizExperts AI Developer Intern Assignment  |  CAD-to-Real Verification", fontsize=14, color="black")
    ax.text(1860, 24, "4 / 4", fontsize=14, color="black", ha="right")

    ax.text(60, 995, "Problem 2: Architecture for Part Location & Dimension Verification", fontsize=26, fontweight="bold", color="black")
    ax.plot([60, 1010], [982, 982], color="black", linewidth=2.5)

    def box(x, y, w, h, text, fs=14):
        p = FancyBboxPatch((x, y), w, h, boxstyle="square,pad=6", facecolor="white", edgecolor="black", linewidth=2.2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="black")

    def arrow(x1, y1, x2, y2):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_width=7,head_length=11", color="black", linewidth=2.2)
        ax.add_patch(a)

    # Flowchart
    box(80, 845, 480, 90, "Inputs: CAD Render, Part Mask,\nReal Photo, Known CAD Dimensions (mm)")
    box(80, 705, 480, 90, "Global Alignment (LoFTR / ECC / Chamfer)\n+ Per-Part Local Shifts (dx, dy, scale)")
    box(80, 565, 480, 90, "Presence Verification (E1 + E2 + E3)\nFilter to PRESENT Parts")

    box(690, 705, 500, 90, "6-DoF Pose Estimation (cv2.solvePnPRansac)\nfrom Reliable Corners / High-Conf Parts")
    box(690, 565, 500, 90, "Reproject 3D CAD Bounds into Photo\n+ Compute Pixel-to-mm Scale Reference")

    box(1320, 635, 510, 105, "Compare Position Error (mm)\n& Size Ratio (%) vs Tolerances\n-> Output PASS / FAIL + Deviations")

    arrow(320, 840, 320, 802)
    arrow(320, 700, 320, 662)
    arrow(568, 750, 682, 750)
    arrow(568, 610, 682, 610)
    arrow(940, 700, 940, 662)
    arrow(1198, 750, 1312, 705)
    arrow(1198, 610, 1312, 670)

    # Formal bullet box
    ax.add_patch(FancyBboxPatch((80, 88), 1750, 425, boxstyle="square,pad=6", facecolor="white", edgecolor="black", linewidth=2.0))
    bullets = [
        ("Reuse Existing Signals:", "Global homography H and per-part local shifts (dx, dy, scale) from Phase 2 directly measure pixel offsets."),
        ("6-DoF Pose (PnP):", "Use high-confidence PRESENT corners/bolts with known 3D CAD coordinates in cv2.solvePnPRansac."),
        ("Metric Scale:", "Convert pixels to millimeters using a known CAD reference dimension (e.g., box width or bolt-to-bolt pitch)."),
        ("Pass / Fail Output:", "Flag FAIL if radial position error (mm) or size ratio (%) exceeds engineering tolerances."),
        ("Limitations:", "Single RGB view misses occluded sides; uncalibrated focal length mixes depth/scale; shadows blur edges."),
        ("Improvements:", "Checkerboard camera calibration, multi-view triangulation, and RGB-D depth sensors for 3D ICP."),
    ]
    by = 458
    for title, desc in bullets:
        ax.text(110, by, f"• {title}", fontsize=15.5, fontweight="bold", color="black")
        ax.text(440, by, desc, fontsize=15, color="black")
        by -= 65

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return Image.fromarray(buf)


def build_pdf(out_pdf: Path = Path("submission.pdf")) -> None:
    used_font = _find_font_path(bold=False)
    print(f"Using font: {used_font}")
    pages = [_make_slide1(), _make_slide2(), _make_slide3(), _make_slide4()]
    tmp_dir = Path("outputs/_pdf_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for quality in (80, 72, 65):
        loaded: List[Image.Image] = []
        for idx, p in enumerate(pages, 1):
            jp = tmp_dir / f"slide_{idx}.jpg"
            p.save(jp, "JPEG", quality=quality, optimize=True)
            loaded.append(Image.open(jp).convert("RGB"))
        loaded[0].save(out_pdf, "PDF", resolution=100.0, save_all=True, append_images=loaded[1:])
        size_bytes = out_pdf.stat().st_size
        print(f"Built {out_pdf} at JPEG quality={quality}: {size_bytes:,} bytes ({size_bytes / 1024:.1f} KB)")
        if size_bytes < 1_000_000:
            break


if __name__ == "__main__":
    build_pdf()
