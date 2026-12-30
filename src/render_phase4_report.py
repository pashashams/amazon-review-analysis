"""Render the Persian Phase 4 report: one Markdown section per A4 page, checked after printing."""
from io import BytesIO

import markdown
import pymupdf
from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

from render_phase2_report import ROOT, TEMP_DIR, embed_repo_images, find_browser, print_pdf
from render_phase3_report import STYLE as BASE_STYLE

SOURCE = ROOT / "reports/phase4_report.md"
PDF = ROOT / "reports/phase4.pdf"
TEMP = ROOT / "tmp/pdfs/phase4_report"
# Reuse the Phase 3 type scale and drop its page-specific rules.
STYLE = "\n".join(line for line in BASE_STYLE.splitlines() if "nth-child(" not in line
                  or line.startswith("tbody")) + """
section {font-size:10.1pt; line-height:1.74; zoom:.935}
td {padding:1.15mm 1.8mm}
blockquote {margin:3mm 0; padding:2.6mm 4mm}
td code {font-size:8.7pt}
th code {color:white}
.tight, section:nth-child(3), section:nth-child(12) {font-size:9.7pt; line-height:1.66}
section:nth-child(3) table, section:nth-child(12) table {font-size:8.8pt}
section:nth-child(3) img {width:92%}
ol, ul {margin:0 0 3mm; padding:0 6mm 0 0}
ol {list-style-type:persian}
section:nth-child(4) img {width:82%}
section:nth-child(7) img, section:nth-child(6) img {width:90%}
"""


def furniture(width, height, i, total):
    buf = BytesIO()
    c = Canvas(buf, pagesize=(width, height), invariant=True)
    c.setStrokeColor(HexColor("#c9d8df"))
    c.setLineWidth(.6)
    c.line(48, height - 41, width - 48, height - 41)
    c.line(48, 38, width - 48, 38)
    c.setFillColor(HexColor("#00796e"))
    c.setFont("Helvetica-Bold", 9)
    c.drawString(48, height - 32, "PHASE 04    /    AMAZON REVIEWS '23")
    c.setFont("Helvetica", 8.5)
    c.setFillColor(HexColor("#476378"))
    c.drawRightString(width - 48, height - 32, "TRACK B    /    ALL BEAUTY")
    c.drawString(48, 23, "DATA ANALYSIS     /     FALL 1405")
    c.setFont("Helvetica-Bold", 9)
    c.drawRightString(width - 48, 23, f"{i:02d}    /    {total:02d}")
    c.save()
    buf.seek(0)
    return PdfReader(buf).pages[0]


def main():
    TEMP.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    sections = SOURCE.read_text(encoding="utf-8").split("\n---\n")
    body = ""
    for text in sections:
        html = markdown.markdown(text, extensions=["tables", "fenced_code"], output_format="html5")
        body += f"<section>{embed_repo_images(html)[0]}</section>"
    page = TEMP / "body.html"
    page.write_text('<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8">'
                    '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
                    'img-src data:; style-src \'unsafe-inline\'">'
                    f"<title>Phase 4 - Amazon Reviews</title><style>{STYLE}</style><body>{body}</body></html>",
                    encoding="utf-8")
    print_pdf(find_browser(), page, TEMP / "body.pdf")
    reader, writer = PdfReader(TEMP / "body.pdf"), PdfWriter()
    total = len(reader.pages)
    for i, original in enumerate(reader.pages, 1):
        sheet = writer.add_page(original)
        sheet.merge_page(furniture(float(sheet.mediabox.width), float(sheet.mediabox.height), i, total))
    writer.add_metadata({"/Title": "مدل نقد آمازون چه آموخته و کجا شکست می‌خورد؟",
                         "/Subject": "Phase 4 | Interpretability, multimodal ablation and decisions"})
    preview = TEMP / "preview.pdf"
    writer.write(preview)
    with pymupdf.open(preview) as doc:
        for i, sheet in enumerate(doc, 1):
            blocks = [b for b in sheet.get_text("blocks") if b[1] > 42 and b[3] < sheet.rect.height - 40]
            print(f"Page {i}, bottom {max((b[3] for b in blocks), default=0):.0f} of {sheet.rect.height:.0f}")
            sheet.get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4)).save(TEMP / f"page-{i:02d}.png")
    if total != len(sections):
        raise ValueError(f"Expected {len(sections)} pages, rendered {total}. Check {TEMP}")
    PDF.write_bytes(preview.read_bytes())
    print("Verified", total, "pages:", PDF)


if __name__ == "__main__":
    main()
