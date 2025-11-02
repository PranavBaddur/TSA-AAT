from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.units import inch
from pptx import Presentation
from pptx.util import Inches, Pt

from .config import CFG


def _pdf_line(c: canvas.Canvas, text: str, x: int, y: int):
    c.drawString(x, y, text)


def build_report(summary_csv: Path, per_sector_info: Dict[str, Dict[str, Path]]) -> Path:
    out_path = CFG.REPORT_DIR / "report.pdf"
    c = canvas.Canvas(str(out_path), pagesize=A4)
    width, height = A4

    # Cover page
    c.setFont("Helvetica-Bold", 18)
    _pdf_line(c, "Multi‑Sector Time‑Series AAT", 72, height - 72)
    c.setFont("Helvetica", 12)
    _pdf_line(c, f"Course: {CFG.COURSE}", 72, height - 110)
    _pdf_line(c, f"Team: {', '.join(CFG.TEAM)}", 72, height - 130)
    _pdf_line(c, f"Data: {CFG.DATA_SOURCE_AGENCY}", 72, height - 150)
    _pdf_line(c, f"SDGs: {CFG.SDG_TAGS}", 72, height - 170)
    c.showPage()

    # Summary metrics
    if summary_csv.exists() and summary_csv.stat().st_size > 0:
        try:
            df = pd.read_csv(summary_csv)
        except Exception:
            df = None
    else:
        df = None
        c.setFont("Helvetica-Bold", 14)
        _pdf_line(c, "Model Comparison Summary", 72, height - 72)
        c.setFont("Helvetica", 10)
        y = height - 100
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                rmse = row.get('RMSE', float('nan'))
                smape = row.get('sMAPE', float('nan'))
                line = (
                    f"Sector={row.get('sector','?')} Best={row.get('best_model','?')} RMSE={rmse:.2f} "
                    f"sMAPE={smape:.2f}"
                )
                _pdf_line(c, line, 72, y)
                y -= 16
                if y < 72:
                    c.showPage()
                    y = height - 72
            c.showPage()
        else:
            _pdf_line(c, "No model comparison data available.", 72, height - 100)
            c.showPage()

    # Per‑sector pages with images
    for sector, assets in per_sector_info.items():
        c.setFont("Helvetica-Bold", 14)
        _pdf_line(c, sector, 72, height - 72)
        y = height - 96
        for key in ["eda", "decomp", "forecast"]:
            img_path = assets.get(key)
            if img_path and Path(img_path).exists():
                try:
                    img = ImageReader(str(img_path))
                    iw, ih = img.getSize()
                    aspect = ih / iw
                    w = width - 2 * 72
                    h = w * aspect
                    if h > height - 2 * 72:
                        h = height - 2 * 72
                        w = h / aspect
                    c.drawImage(img, 72, y - h, width=w, height=h, preserveAspectRatio=True)
                    y -= h + 24
                except Exception:
                    pass
        c.showPage()

    c.save()
    return out_path


def build_slides(summary_csv: Path, per_sector_info: Dict[str, Dict[str, Path]]) -> Path:
    prs = Presentation()
    # Title slide
    slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = "Multi‑Sector Time‑Series AAT"
    slide.placeholders[1].text = f"Course: {CFG.COURSE}\nTeam: {', '.join(CFG.TEAM)}\nSDGs: {CFG.SDG_TAGS}"

    # Summary slide
    layout = prs.slide_layouts[5]
    slide = prs.slides.add_slide(layout)
    slide.shapes.title.text = "Model Comparison Summary"
    if summary_csv.exists() and summary_csv.stat().st_size > 0:
        try:
            df = pd.read_csv(summary_csv)
        except Exception:
            df = None
        if df is not None and not df.empty:
            tx = []
            for _, row in df.iterrows():
                rmse = row.get('RMSE', float('nan'))
                smape = row.get('sMAPE', float('nan'))
                tx.append(f"{row.get('sector','?')}: {row.get('best_model','?')} | RMSE={rmse:.2f} | sMAPE={smape:.2f}")
            body = slide.shapes.add_textbox(Inches(1), Inches(1.5), Inches(8), Inches(4))
            tf = body.text_frame
            tf.clear()
            for i, line in enumerate(tx):
                p = tf.add_paragraph() if i > 0 else tf.paragraphs[0]
                p.text = line
                p.font.size = Pt(14)
        else:
            slide.shapes.add_textbox(Inches(1), Inches(1.5), Inches(8), Inches(2)).text_frame.text = "No model comparison data available."

    # Sector slides
    for sector, assets in per_sector_info.items():
        slide = prs.slides.add_slide(layout)
        slide.shapes.title.text = sector
        x = Inches(0.5)
        y = Inches(1.2)
        w = Inches(4.5)
        h = Inches(3.0)
        for key in ["eda", "decomp", "forecast"]:
            img_path = assets.get(key)
            if img_path and Path(img_path).exists():
                slide.shapes.add_picture(str(img_path), x, y, width=w, height=h)
                x = Inches(5.2)
            else:
                pass
    out_path = CFG.REPORT_DIR / "slides.pptx"
    prs.save(str(out_path))
    return out_path
