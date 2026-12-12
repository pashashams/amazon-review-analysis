"""Render editable Persian Markdown; overlay vector running heads and verify each page."""
from io import BytesIO

import markdown
import pymupdf
from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

from render_phase2_report import ROOT, TEMP_DIR, embed_repo_images, find_browser, print_pdf

SOURCE = ROOT / "reports/phase3_report.md"
PDF = ROOT / "reports/phase3.pdf"
TEMP = ROOT / "tmp/pdfs/phase3_report"
STYLE = """
@page {size: A4; margin: 20mm 17mm 19mm}
* {box-sizing: border-box}
html, body {margin: 0; padding: 0; color: #1b3545; direction: rtl; text-align:right;
 font: 10.5pt/1.84 Tahoma,Arial,sans-serif; -webkit-print-color-adjust:exact; print-color-adjust:exact}
section + section {break-before:page}
h1, h2, h3 {margin:0; break-after:avoid; color:#123c50; line-height:1.55}
h1 {font-size:21pt; letter-spacing:0; padding:3.5mm 0 2mm; color:#113c50}
h1 + p {font-size:9.5pt; color:#49687a; margin:0 0 7mm}
h2 {font-size:16.2pt; border-right:1.4mm solid #00796e; padding:0 3mm 0 0; margin:0 0 4mm}
section:first-child h2 {font-size:14pt}
h3 {font-size:12.2pt; margin:4mm 0 1.5mm; color:#007267}
p {margin:0 0 2.7mm; orphans:2; widows:2}
strong {color:#123e50}
blockquote {margin:4mm 0; background:#e8f6f3; padding:3.3mm 4mm; border-right:1mm solid #00796e}
blockquote p {margin:0}
img {display:block; width:100%; height:auto; margin:3.5mm auto 0}
p:has(img) {margin:0}
p:has(> em:only-child) {font-size:9.1pt; color:#46677a; line-height:1.75; margin:1mm 0 4mm}
em {font-style:normal}
table {width:100%; border-collapse:collapse; margin:3mm 0 4mm; font-size:9.1pt; line-height:1.65;
 font-variant-numeric: tabular-nums; break-inside:avoid}
th,td {padding:1.5mm 1.8mm; vertical-align:middle; border-bottom:.22mm solid #d5e1e6}
th {background:#17445a; color:white}
tbody tr:nth-child(even) {background:#f1f6f8}
section:nth-child(4) table {font-size:8.9pt}
section:nth-child(4) tbody tr:nth-child(3) {background:#d8f1eb}
section:nth-child(4) td,section:nth-child(4) th {padding:1.47mm 1.3mm}
section:nth-child(8) td:first-child {direction:ltr; white-space:nowrap}
section:nth-child(9) td:first-child {width:43%}
code {font-size:9.4pt; direction:ltr; unicode-bidi:isolate; display:inline-block; color:#124861;
 font-family:Consolas,monospace; white-space:nowrap}
pre {direction:ltr; text-align:left; background:#eff4f7; padding:2.5mm 4mm; margin:2.5mm 0; line-height:1.38}
pre code {display:block; white-space:pre; line-height:1.42}
a {color:#00685f; text-decoration:none; border-bottom: .2mm solid #a2c7c5}
section:nth-child(3),section:nth-child(5),section:nth-child(9) {font-size:10.1pt; line-height:1.72}
section:nth-child(3) td,section:nth-child(5) td,section:nth-child(9) td {padding:1.2mm 1.8mm}
section:nth-child(5) img {width:89%}
section:nth-child(9) {font-size:9.85pt}
section:nth-child(9) table {font-size:8.9pt}
section:nth-child(9) table code {font-size:8.5pt}
"""


def body_html():
    pages = SOURCE.read_text(encoding="utf-8-sig").split("\n---\n")
    blocks = []
    for page in pages:
        fragment = markdown.markdown(page, extensions=["tables", "fenced_code"], output_format="html5")
        embedded, _ = embed_repo_images(fragment)
        blocks.append(f"<section>{embedded}</section>")
    html = ('<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
            'img-src data:; style-src \'unsafe-inline\'">'
            f'<title>Phase 3 - Amazon Reviews</title><style>{STYLE}</style>'
            f'<body>{"".join(blocks)}</body></html>')
    return html, len(pages)


def furniture(width, height, i, total):
    buf = BytesIO()
    c = Canvas(buf, pagesize=(width, height), invariant=True)
    c.setStrokeColor(HexColor("#c9d8df"))
    c.setLineWidth(.6)
    c.line(48, height-41, width-48, height-41)
    c.line(48, 38, width-48, 38)
    c.setFillColor(HexColor("#00796e"))
    c.setFont("Helvetica-Bold", 9)
    c.drawString(48, height-32, "PHASE 03    /    AMAZON REVIEWS '23")
    c.setFont("Helvetica", 8.5)
    c.setFillColor(HexColor("#476378"))
    c.drawRightString(width-48, height-32, "TRACK B    /    ALL BEAUTY")
    c.drawString(48, 23, "DATA ANALYSIS     /     FALL 1405")
    c.setFont("Helvetica-Bold", 9)
    c.drawRightString(width-48, 23, f"{i:02d}    /    {total:02d}")
    c.save()
    buf.seek(0)
    return PdfReader(buf).pages[0]


def main():
    TEMP.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)  # shared browser profile scratch area
    html, expected = body_html()
    path = TEMP / "body.html"
    path.write_text(html, encoding="utf-8")
    print_pdf(find_browser(), path, TEMP / "body.pdf")
    reader = PdfReader(TEMP / "body.pdf")
    writer = PdfWriter()
    total = len(reader.pages)
    for i, original in enumerate(reader.pages, 1):
        page = writer.add_page(original)
        page.merge_page(furniture(float(page.mediabox.width), float(page.mediabox.height), i, total))
    writer.add_metadata({"/Title": "پیش‌بینی امتیاز نقد برای محصولات جدید آمازون",
                         "/Subject": "Phase 3 | Product-disjoint classification benchmark"})
    preview = TEMP / "preview.pdf"
    writer.write(preview)
    with pymupdf.open(preview) as doc:
        if len(doc) != total:
            raise ValueError("Readers disagree on PDF length")
        for i, page in enumerate(doc, 1):
            blocks = [b for b in page.get_text("blocks") if b[1] > 42 and b[3] < page.rect.height-40]
            print(f"Page {i}, blocks {len(blocks)}, bottom {max((b[3] for b in blocks), default=0):.1f}")
            page.get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4)).save(TEMP / f"page-{i:02d}.png")
    if total != expected:
        raise ValueError(f"Expected {expected} pages, rendered {total}. Check {TEMP}.")
    PDF.write_bytes(preview.read_bytes())
    print(f"Verified {total} pages: {PDF}")


if __name__ == "__main__":
    main()
