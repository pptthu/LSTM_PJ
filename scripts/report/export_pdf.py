"""Xuất báo cáo Markdown sang PDF: Markdown -> HTML (python-markdown) -> PDF (Edge/Chrome headless).

Chạy từ gốc repo:
    python scripts/report/export_pdf.py docs/report/bao_cao_vi.md

Tạo <tên>.html và <tên>.pdf cạnh file md (cả hai bị .gitignore: PDF có thể chứa MSSV).
MSSV: điền vào file --mssv (CSV "họ tên,mssv", không commit) để thay chỗ "[điền khi xuất PDF]".
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import markdown

PLACEHOLDER = "[điền khi xuất PDF]"

CSS = """
@page { size: A4; margin: 20mm 18mm 20mm 18mm; }
body { font-family: "Times New Roman", "Segoe UI", serif; font-size: 12pt; line-height: 1.45; color: #111; }
h1 { font-size: 20pt; text-align: center; margin: 18px 0; }
h2 { font-size: 16pt; border-bottom: 1px solid #999; padding-bottom: 4px; margin-top: 28px; page-break-before: always; }
h3 { font-size: 13pt; margin-top: 18px; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 10pt; page-break-inside: avoid; }
th, td { border: 1px solid #888; padding: 4px 6px; vertical-align: top; }
th { background: #eee; }
code { font-family: Consolas, monospace; font-size: 9.5pt; }
pre { background: #f5f5f5; border: 1px solid #ddd; padding: 8px; font-size: 9pt; white-space: pre-wrap; }
img { display: block; max-width: 92%; max-height: 120mm; margin: 10px auto 4px; }
p > em:only-child { display: block; text-align: center; font-size: 10pt; }
hr { display: none; }
.cover { text-align: center; page-break-after: always; }
.cover table { width: 92%; margin: 18px auto; font-size: 11pt; }
.cover p { margin: 6px 0; }
"""


def slugify(value: str, separator: str = "-") -> str:
    """Giống GitHub: chữ thường, bỏ dấu câu, giữ chữ có dấu, khoảng trắng -> '-'."""
    value = unicodedata.normalize("NFC", value).strip().lower()
    value = re.sub(r"[^\w\- ]", "", value)
    return value.replace(" ", separator)


def fill_mssv(text: str, mssv_file: Path | None) -> str:
    if mssv_file is None:
        return text
    with mssv_file.open(encoding="utf-8") as f:
        rows = {r[0].strip(): r[1].strip() for r in csv.reader(f) if len(r) >= 2}
    out = []
    for line in text.splitlines():
        for name, mssv in rows.items():
            if f"| {name} |" in line and PLACEHOLDER in line:
                line = line.replace(PLACEHOLDER, mssv)
        out.append(line)
    return "\n".join(out)


def find_browser() -> str:
    for c in [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]:
        if Path(c).exists():
            return c
    for name in ("msedge", "google-chrome", "chromium", "chrome"):
        if shutil.which(name):
            return shutil.which(name)
    raise SystemExit("Không tìm thấy Edge/Chrome để in PDF.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("md", type=Path)
    ap.add_argument("--mssv", type=Path, default=None, help="CSV 'họ tên,mssv' (không commit)")
    args = ap.parse_args()

    md_path = args.md.resolve()
    text = fill_mssv(md_path.read_text(encoding="utf-8"), args.mssv)
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "md_in_html", "toc"],
        extension_configs={"toc": {"slugify": slugify}},
    )
    title = re.search(r"^# (.+)$", text, flags=re.M)
    html = (
        "<!doctype html><html lang='vi'><head><meta charset='utf-8'>"
        f"<title>{title.group(1) if title else md_path.stem}</title><style>{CSS}</style></head>"
        f"<body>{body}</body></html>"
    )
    html_path = md_path.with_suffix(".html")
    pdf_path = md_path.with_suffix(".pdf")
    html_path.write_text(html, encoding="utf-8")

    subprocess.run(
        [find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={pdf_path}", html_path.as_uri()],
        check=True, capture_output=True, timeout=180,
    )
    print(f"HTML: {html_path}\nPDF:  {pdf_path}")


if __name__ == "__main__":
    main()
