"""Render the Persian final report: one Markdown section per A4 page, checked after printing."""
import re
from io import BytesIO

import markdown
import pymupdf
from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

from render_phase2_report import ROOT, TEMP_DIR, embed_repo_images, find_browser, print_pdf
from render_phase3_report import STYLE as BASE_STYLE

SOURCE = ROOT / "reports/final/final_report.md"
PDF = ROOT / "reports/final/final_report.pdf"
TEMP = ROOT / "tmp/pdfs/final_report"
STYLE = "\n".join(line.replace("p:has(> em:only-child)", "p.note") for line in BASE_STYLE.splitlines()
                  if "nth-child(" not in line or line.startswith("tbody")) + """
section {font-size:10pt; line-height:1.72; zoom:.935}
td {padding:1.05mm 1.7mm}
blockquote {margin:3mm 0; padding:2.6mm 4mm}
td code {font-size:8.6pt}
th code {color:white}
ol, ul {margin:0 0 2.6mm; padding:0 6mm 0 0}
ol {list-style-type:persian}
li {margin-bottom:.6mm}
.dense {font-size:9.5pt; line-height:1.62}
.dense table {font-size:8.6pt; line-height:1.55}
.w90 img {width:90%} .w82 img {width:82%} .w74 img {width:74%}
.refs {direction:ltr; text-align:left; font-size:8.9pt; line-height:1.5}
.refs ol {list-style-type:decimal; padding:0 0 0 7mm}
.refs li {margin-bottom:1.1mm}
.toc td {padding:.8mm 1.7mm}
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
    c.drawString(48, height - 32, "FINAL REPORT    /    AMAZON REVIEWS '23")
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
        name = ""
        first, _, rest = text.strip().partition("\n")
        if first.startswith("<!-- page:"):  # layout class for one page
            name, text = first.removeprefix("<!-- page:").removesuffix("-->").strip(), rest
        html = markdown.markdown(text, extensions=["tables", "fenced_code"], output_format="html5")
        html = re.sub(r"<p><em>((?:(?!</?em>|</p>).)*)</em></p>", r'<p class="note"><em>\1</em></p>', html, flags=re.S)
        html = html.replace('src="../../figures/', 'src="../figures/')  # the shared helper resolves from reports/
        body += f'<section class="{name}">{embed_repo_images(html)[0]}</section>'
    page = TEMP / "body.html"
    page.write_text('<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8">'
                    '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
                    'img-src data:; style-src \'unsafe-inline\'">'
                    f"<title>Final report - Amazon Reviews</title><style>{STYLE}</style><body>{body}</body></html>",
                    encoding="utf-8")
    print_pdf(find_browser(), page, TEMP / "body.pdf")
    reader, writer = PdfReader(TEMP / "body.pdf"), PdfWriter()
    total = len(reader.pages)
    for i, original in enumerate(reader.pages, 1):
        sheet = writer.add_page(original)
        sheet.merge_page(furniture(float(sheet.mediabox.width), float(sheet.mediabox.height), i, total))
    writer.add_metadata({"/Title": "آیا فرادادهٔ محصول چیزی به متن نقد اضافه می‌کند؟",
                         "/Subject": "Final report | Data Analysis, Fall 1405 | Track B"})
    preview = TEMP / "preview.pdf"
    writer.write(preview)
    for old in TEMP.glob("page-*.png"):
        old.unlink()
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
