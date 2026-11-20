"""Render the Persian Phase 2 Markdown report to a verified PDF.

Run from the repository root after ``reports/phase2_report.md`` exists:

    python .\src\render_phase2_report.py

The renderer performs no network access. Local report images must resolve to
regular files inside this repository; they are embedded as data URLs before a
headless Chrome/Edge print. The resulting PDF is reopened with pypdf and every
page is rendered to PNG with PyMuPDF for visual quality assurance.
"""

from __future__ import annotations

import base64
import html
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "phase2_report.md"
OUTPUT_PDF = ROOT / "reports" / "phase2.pdf"
TEMP_DIR = ROOT / "tmp" / "pdfs" / "phase2_report"
TEMP_HTML = TEMP_DIR / "phase2_report.html"

IMAGE_SRC_PATTERN = re.compile(
    r"(?P<prefix><img\b[^>]*?\bsrc\s*=\s*)"
    r"(?P<quote>[\"'])(?P<src>.*?)(?P=quote)",
    flags=re.IGNORECASE | re.DOTALL,
)
IMAGE_TAG_PATTERN = re.compile(r"<img\b[^>]*>", flags=re.IGNORECASE | re.DOTALL)
EMBEDDED_IMAGE_SRC_PATTERN = re.compile(
    r"\bsrc\s*=\s*([\"'])data:image/[^\"']+\1",
    flags=re.IGNORECASE | re.DOTALL,
)


class ReportRenderError(RuntimeError):
    """A clear, user-actionable report rendering failure."""


def load_dependencies():
    missing = []

    try:
        import markdown  # type: ignore
    except ImportError:
        markdown = None
        missing.append("markdown")

    try:
        import pymupdf as fitz  # type: ignore
    except ImportError:
        try:
            import fitz  # type: ignore
        except ImportError:
            fitz = None
            missing.append("PyMuPDF (module: pymupdf)")

    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        PdfReader = None
        missing.append("pypdf")

    if missing:
        raise ReportRenderError(
            "Missing PDF-render dependencies: "
            + ", ".join(missing)
            + ". Install them in the active Python environment before rerunning."
        )

    return markdown, fitz, PdfReader


def find_browser() -> Path:
    """Find a local Chrome or Edge executable without downloading anything."""
    candidates = []

    for executable in (
        "chrome.exe",
        "msedge.exe",
        "chrome",
        "google-chrome",
        "chromium",
        "microsoft-edge",
    ):
        found = shutil.which(executable)
        if found:
            candidates.append(Path(found))

    program_files = [
        os.environ.get("PROGRAMFILES"),
        os.environ.get("PROGRAMFILES(X86)"),
        os.environ.get("LOCALAPPDATA"),
    ]
    relative_locations = (
        Path("Google/Chrome/Application/chrome.exe"),
        Path("Microsoft/Edge/Application/msedge.exe"),
    )
    for base in program_files:
        if not base:
            continue
        for relative in relative_locations:
            candidates.append(Path(base) / relative)

    # Stable fallbacks cover shells where Windows environment variables are
    # unavailable to the Python process.
    candidates.extend(
        [
            Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
            Path("C:/Program Files (x86)/Google/Chrome/Application/chrome.exe"),
            Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe"),
            Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
        ]
    )

    seen = set()
    for candidate in candidates:
        try:
            resolved = candidate.expanduser().resolve()
        except OSError:
            continue
        key = os.path.normcase(str(resolved))
        if key in seen:
            continue
        seen.add(key)
        if resolved.is_file():
            return resolved

    raise ReportRenderError(
        "No installed Chrome or Microsoft Edge executable was found. "
        "Install one locally or add it to PATH; this renderer never downloads a browser."
    )


def resolve_repo_image(source: str) -> Path:
    """Resolve an image reference and require it to remain inside ROOT."""
    decoded = html.unescape(source).strip()
    if not decoded:
        raise ReportRenderError("The report contains an image with an empty src.")

    parsed = urlsplit(decoded)
    if parsed.scheme.lower() in {"http", "https"} or decoded.startswith("//"):
        raise ReportRenderError(
            f"Network image references are forbidden in the report: {decoded}"
        )
    if parsed.scheme.lower() == "data":
        raise ReportRenderError(
            "Pre-embedded data images are not accepted; reference a repository image file instead."
        )

    if parsed.scheme.lower() == "file":
        candidate = Path(url2pathname(unquote(parsed.path)))
    else:
        # On Windows, urlsplit sees the drive letter of C:\\... as a scheme.
        raw_path = unquote(parsed.path if parsed.scheme == "" else decoded)
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = SOURCE.parent / candidate

    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ReportRenderError(
            f"Report image does not exist: {source} (resolved from {SOURCE.parent})"
        ) from exc
    except OSError as exc:
        raise ReportRenderError(f"Cannot resolve report image {source}: {exc}") from exc

    root_resolved = ROOT.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ReportRenderError(
            f"Report image escapes the repository and is not allowed: {resolved}"
        ) from exc

    if not resolved.is_file():
        raise ReportRenderError(f"Report image is not a regular file: {resolved}")
    return resolved


def image_data_url(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(path.name)
    if not mime_type or not mime_type.startswith("image/"):
        raise ReportRenderError(f"Unsupported report image type: {path}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def embed_repo_images(rendered_markdown: str) -> tuple[str, list[Path]]:
    resolved_images = []

    def replace(match: re.Match) -> str:
        source = match.group("src")
        path = resolve_repo_image(source)
        resolved_images.append(path)
        data_url = image_data_url(path)
        return (
            match.group("prefix")
            + match.group("quote")
            + data_url
            + match.group("quote")
        )

    embedded = IMAGE_SRC_PATTERN.sub(replace, rendered_markdown)
    for tag in IMAGE_TAG_PATTERN.findall(embedded):
        if not EMBEDDED_IMAGE_SRC_PATTERN.search(tag):
            raise ReportRenderError(
                "An image tag could not be embedded safely. Use a quoted local "
                "image path inside the repository."
            )
    return embedded, resolved_images


def build_html(markdown_module) -> tuple[str, list[Path]]:
    if not SOURCE.is_file():
        raise ReportRenderError(
            f"Markdown source is missing: {SOURCE}. Create the report before rendering."
        )

    source_text = SOURCE.read_text(encoding="utf-8-sig")
    if not source_text.strip():
        raise ReportRenderError(f"Markdown source is empty: {SOURCE}")

    body = markdown_module.markdown(
        source_text,
        extensions=[
            "tables",
            "fenced_code",
            "sane_lists",
            "toc",
        ],
        output_format="html5",
    )
    body, images = embed_repo_images(body)

    stylesheet = r"""
        :root {
            color-scheme: light;
            --ink: #172033;
            --muted: #536176;
            --accent: #1f5f8b;
            --accent-soft: #e9f2f8;
            --line: #cbd5e1;
            --panel: #f7f9fc;
        }

        @page {
            size: A4;
            margin: 18mm 16mm 20mm 16mm;
            @bottom-center {
                content: "صفحه " counter(page) " از " counter(pages);
                font-family: Tahoma, Arial, sans-serif;
                font-size: 8.5pt;
                color: #667085;
            }
        }

        * { box-sizing: border-box; }

        html, body {
            margin: 0;
            padding: 0;
            background: #fff;
            color: var(--ink);
            direction: rtl;
            font-family: Tahoma, Arial, sans-serif;
            font-size: 10.5pt;
            line-height: 1.82;
            text-align: right;
            -webkit-print-color-adjust: exact;
            print-color-adjust: exact;
        }

        main { width: 100%; }

        h1, h2, h3, h4 {
            color: #143d59;
            line-height: 1.45;
            page-break-after: avoid;
            break-after: avoid-page;
        }

        h1 {
            font-size: 22pt;
            text-align: center;
            margin: 0 0 12mm;
            padding: 7mm 5mm;
            color: #fff;
            background: linear-gradient(120deg, #143d59, #2878a7);
            border-radius: 3mm;
        }

        h2 {
            font-size: 15pt;
            margin: 9mm 0 3mm;
            padding: 2.2mm 3mm;
            border-right: 1.2mm solid var(--accent);
            background: var(--accent-soft);
        }

        h3 { font-size: 12.5pt; margin: 6mm 0 2mm; }
        h4 { font-size: 11pt; margin: 5mm 0 2mm; }

        p { margin: 0 0 3.2mm; orphans: 3; widows: 3; }
        strong { color: #102f46; }
        a { color: #145f8c; text-decoration: none; }

        ul, ol {
            margin: 1.5mm 0 4mm;
            padding-right: 7mm;
            padding-left: 0;
        }

        li { margin: 0.8mm 0; }

        blockquote {
            margin: 4mm 0;
            padding: 3mm 4mm;
            color: #344054;
            background: #f2f6fa;
            border-right: 1mm solid #6e9fbd;
            page-break-inside: avoid;
        }

        table {
            width: 100%;
            margin: 4mm 0 6mm;
            border-collapse: collapse;
            font-size: 9pt;
            page-break-inside: auto;
        }

        thead { display: table-header-group; }
        tr { page-break-inside: avoid; break-inside: avoid; }

        th, td {
            border: 0.25mm solid var(--line);
            padding: 1.8mm 2.2mm;
            vertical-align: top;
            overflow-wrap: anywhere;
        }

        th {
            color: #fff;
            background: #285f7f;
            font-weight: 700;
        }

        tbody tr:nth-child(even) { background: #f7fafc; }

        code, pre {
            direction: ltr;
            text-align: left;
            font-family: Consolas, "Courier New", monospace;
        }

        code {
            padding: 0.2mm 1mm;
            background: #eef2f6;
            border-radius: 1mm;
            font-size: 0.92em;
            unicode-bidi: embed;
        }

        pre {
            margin: 3mm 0 5mm;
            padding: 3mm 4mm;
            color: #e6edf3;
            background: #182433;
            border-radius: 2mm;
            font-size: 8.5pt;
            line-height: 1.55;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            page-break-inside: avoid;
        }

        pre code { padding: 0; color: inherit; background: transparent; }

        img {
            display: block;
            max-width: 100%;
            max-height: 188mm;
            width: auto;
            height: auto;
            margin: 4mm auto 6mm;
            object-fit: contain;
            page-break-inside: avoid;
            break-inside: avoid-page;
        }

        hr {
            margin: 7mm 0;
            border: 0;
            border-top: 0.35mm solid var(--line);
        }

        h2, h3, h4, table, blockquote, pre, img {
            scroll-margin-top: 0;
        }
    """

    document = f"""<!doctype html>
<html lang="fa" dir="rtl">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy"
        content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; font-src data:">
  <title>گزارش فاز دوم - تحلیل داده‌های مرورهای آمازون</title>
  <style>{stylesheet}</style>
</head>
<body>
  <main>{body}</main>
</body>
</html>
"""
    return document, images


def print_pdf(browser: Path, html_path: Path, output_pdf: Path) -> None:
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    if output_pdf.exists():
        output_pdf.unlink()

    profile_dir = Path(
        tempfile.mkdtemp(prefix="browser-profile-", dir=TEMP_DIR)
    ).resolve()
    command = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--disable-extensions",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-default-apps",
        "--disable-sync",
        "--metrics-recording-only",
        "--no-first-run",
        "--no-default-browser-check",
        "--no-pdf-header-footer",
        "--print-to-pdf-no-header",
        f"--user-data-dir={profile_dir}",
        f"--print-to-pdf={output_pdf.resolve()}",
        html_path.resolve().as_uri(),
    ]

    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ReportRenderError(
            f"Headless browser timed out after {exc.timeout} seconds."
        ) from exc
    finally:
        expected_parent = TEMP_DIR.resolve()
        if profile_dir.parent == expected_parent and profile_dir.name.startswith(
            "browser-profile-"
        ):
            shutil.rmtree(profile_dir, ignore_errors=True)

    if result.returncode != 0:
        details = (result.stderr or result.stdout or "no browser output").strip()
        raise ReportRenderError(
            f"Headless browser failed with exit code {result.returncode}: {details}"
        )
    if not output_pdf.is_file() or output_pdf.stat().st_size == 0:
        details = (result.stderr or result.stdout or "no browser output").strip()
        raise ReportRenderError(
            "Browser returned successfully but did not create a nonempty PDF. "
            f"Browser output: {details}"
        )


def verify_and_render_pages(pdf_reader_class, fitz_module) -> list[Path]:
    try:
        reader = pdf_reader_class(str(OUTPUT_PDF))
    except Exception as exc:
        raise ReportRenderError(f"pypdf could not reopen {OUTPUT_PDF}: {exc}") from exc

    page_count = len(reader.pages)
    if page_count < 1:
        raise ReportRenderError("The generated PDF contains no pages.")
    for number, page in enumerate(reader.pages, start=1):
        width = float(page.mediabox.width)
        height = float(page.mediabox.height)
        if width <= 0 or height <= 0:
            raise ReportRenderError(
                f"PDF page {number} has an invalid media box: {width} x {height}"
            )

    for stale in TEMP_DIR.glob("page-*.png"):
        if stale.is_file():
            stale.unlink()

    try:
        document = fitz_module.open(str(OUTPUT_PDF))
    except Exception as exc:
        raise ReportRenderError(f"PyMuPDF could not open {OUTPUT_PDF}: {exc}") from exc

    rendered = []
    try:
        if document.page_count != page_count:
            raise ReportRenderError(
                "pypdf/PyMuPDF page-count disagreement: "
                f"{page_count} vs {document.page_count}"
            )
        matrix = fitz_module.Matrix(2.0, 2.0)
        for index in range(document.page_count):
            page = document.load_page(index)
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            output = TEMP_DIR / f"page-{index + 1:03d}.png"
            pixmap.save(str(output))
            if not output.is_file() or output.stat().st_size == 0:
                raise ReportRenderError(f"Page preview was not written: {output}")
            rendered.append(output)
    finally:
        document.close()

    return rendered


def main() -> int:
    try:
        markdown_module, fitz_module, pdf_reader_class = load_dependencies()
        browser = find_browser()
        TEMP_DIR.mkdir(parents=True, exist_ok=True)

        document, images = build_html(markdown_module)
        TEMP_HTML.write_text(document, encoding="utf-8")
        print_pdf(browser, TEMP_HTML, OUTPUT_PDF)
        rendered_pages = verify_and_render_pages(pdf_reader_class, fitz_module)

        print("Phase 2 report PDF rendered and structurally verified.")
        print(f"Browser: {browser}")
        print(f"Markdown source: {SOURCE}")
        print(f"Embedded repository images: {len(images)}")
        for image_path in images:
            print(f"  image: {image_path}")
        print(f"HTML preview source: {TEMP_HTML}")
        print(f"PDF: {OUTPUT_PDF}")
        print(f"Rendered pages: {len(rendered_pages)}")
        for page_path in rendered_pages:
            print(f"  page: {page_path}")
        print("Inspect every rendered page PNG before accepting the PDF.")
        return 0

    except ReportRenderError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
