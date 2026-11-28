"""Dựng báo cáo Word (.docx) từ bản Markdown gốc (docs/report/bao_cao_vi.md).

Chạy từ gốc repo:
    python scripts/report/build_docx.py docs/report/bao_cao_vi.md [--mssv mssv.csv] [--update]

- Bìa, mục lục (field TOC), danh mục hình, header/footer, số trang (La Mã cho phần đầu, số Ả Rập cho thân bài).
- --mssv: CSV "họ tên,mssv" nằm ngoài repo, điền vào chỗ "[điền khi xuất PDF]".
- --update: mở bằng Word/WPS qua COM (Windows) để cập nhật số trang trong mục lục và xuất thêm PDF.
File .docx/.pdf xuất ra bị .gitignore (có thể chứa MSSV).
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

PLACEHOLDER = "[điền khi xuất PDF]"
FONT = "Times New Roman"
MONO = "Consolas"
NAVY = RGBColor(0x1F, 0x38, 0x64)
HEADER_TEXT = "Báo cáo đồ án Học sâu — Nhóm 1"
TEXT_WIDTH_CM = 16.0

INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\*[^*\s][^*]*?\*|\[[^\]]+\]\([^)]+\)|<https?://[^>]+>|<br>)")


# ---------- tiện ích XML ----------

def set_fonts(rpr_owner, name: str) -> None:
    rpr = rpr_owner.get_or_add_rPr() if hasattr(rpr_owner, "get_or_add_rPr") else rpr_owner
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for k in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if fonts.get(qn(k)) is not None:
            del fonts.attrib[qn(k)]
    for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(k), name)


def add_field(paragraph, instr: str, placeholder: str = "") -> None:
    run = paragraph.add_run()
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin"); b.set(qn("w:dirty"), "true")
    run._r.append(b)
    run = paragraph.add_run()
    t = OxmlElement("w:instrText"); t.set(qn("xml:space"), "preserve"); t.text = f" {instr} "
    run._r.append(t)
    run = paragraph.add_run()
    s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate")
    run._r.append(s)
    paragraph.add_run(placeholder)
    run = paragraph.add_run()
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end")
    run._r.append(e)


def shade(cell_or_par, fill: str) -> None:
    el = cell_or_par._tc.get_or_add_tcPr() if hasattr(cell_or_par, "_tc") else cell_or_par._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    el.append(shd)


def page_numbering(section, fmt: str, start: int = 1) -> None:
    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))
    section._sectPr.append(pg)


def bottom_border(paragraph, color: str = "1F3864", size: int = 8) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single"); b.set(qn("w:sz"), str(size)); b.set(qn("w:space"), "4"); b.set(qn("w:color"), color)
    bdr.append(b)
    ppr.append(bdr)


# ---------- văn bản inline ----------

def add_inline(paragraph, text: str, size: float | None = None, bold: bool = False, italic: bool = False) -> None:
    for part in INLINE.split(text):
        if not part:
            continue
        b, i, mono = bold, italic, False
        if part == "<br>":
            paragraph.add_run().add_break(WD_BREAK.LINE)
            continue
        if part.startswith("**") and part.endswith("**"):
            part, b = part[2:-2], True
        elif part.startswith("`") and part.endswith("`"):
            part, mono = part[1:-1], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, i = part[1:-1], True
        elif part.startswith("[") and "](" in part:
            part = part[1:part.index("](")]
        elif part.startswith("<http"):
            part = part[1:-1]
        # bold/italic lồng trong nhau ở mức đơn giản
        for sub in re.split(r"(\*\*.+?\*\*|`[^`]+`)", part) if (i or b) and not mono else [part]:
            if not sub:
                continue
            bb, mm = b, mono
            if sub.startswith("**") and sub.endswith("**"):
                sub, bb = sub[2:-2], True
            elif sub.startswith("`") and sub.endswith("`"):
                sub, mm = sub[1:-1], True
            run = paragraph.add_run(sub)
            # chỉ gán khi True; gán False sẽ đè style (tiêu đề mất đậm, chú thích mất nghiêng)
            run.bold = True if bb else None
            run.italic = True if i else None
            if mm:
                run.font.name = MONO
                set_fonts(run._r, MONO)
                run.font.size = Pt((size or 12) - 2)
            elif size:
                run.font.size = Pt(size)


# ---------- dựng tài liệu ----------

class Builder:
    def __init__(self, md_dir: Path):
        self.md_dir = md_dir
        self.doc = Document()
        self._styles()

    def _styles(self) -> None:
        st = self.doc.styles
        normal = st["Normal"]
        normal.font.name, normal.font.size = FONT, Pt(12)
        set_fonts(normal.element, FONT)
        normal.paragraph_format.space_after = Pt(6)
        normal.paragraph_format.line_spacing = 1.3
        for name, size, before, after in (("Heading 1", 16, 0, 12), ("Heading 2", 13, 12, 6), ("Heading 3", 12, 10, 4)):
            h = st[name]
            h.font.name, h.font.size, h.font.bold, h.font.color.rgb = FONT, Pt(size), True, NAVY
            h.font.italic = False
            set_fonts(h.element, FONT)
            pf = h.paragraph_format
            pf.space_before, pf.space_after, pf.keep_with_next = Pt(before), Pt(after), True
        cap = st["Caption"]
        cap.font.name, cap.font.size, cap.font.italic, cap.font.bold = FONT, Pt(10.5), True, False
        cap.font.color.rgb = RGBColor(0x26, 0x26, 0x26)
        set_fonts(cap.element, FONT)
        cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(10)
        for name in ("List Bullet", "List Bullet 2"):
            st[name].font.name = FONT
            st[name].paragraph_format.space_after = Pt(3)

        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Cm(21), Cm(29.7)
        sec.top_margin = sec.bottom_margin = Cm(2.5)
        sec.left_margin, sec.right_margin = Cm(3), Cm(2)

    # --- khối ---
    def para(self, text: str, align=None, size=None, bold=False, italic=False, style=None, after=None):
        p = self.doc.add_paragraph(style=style)
        add_inline(p, text, size=size, bold=bold, italic=italic)
        if align is not None:
            p.alignment = align
        if after is not None:
            p.paragraph_format.space_after = Pt(after)
        return p

    def heading(self, text: str, level: int, page_break: bool = False):
        p = self.doc.add_heading(level=level)
        if page_break:
            p.paragraph_format.page_break_before = True
        add_inline(p, text)
        if level == 1:
            bottom_border(p)
        return p

    def table(self, rows: list[str], font_size: float = 10, width_cm: float = TEXT_WIDTH_CM):
        cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
        header, spec, body = cells[0], cells[1], cells[2:]
        aligns = []
        for s in spec:
            s = s.strip()
            aligns.append(WD_ALIGN_PARAGRAPH.CENTER if s.startswith(":") and s.endswith(":")
                          else WD_ALIGN_PARAGRAPH.RIGHT if s.endswith(":") else WD_ALIGN_PARAGRAPH.LEFT)
        t = self.doc.add_table(rows=1 + len(body), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        ncol = len(header)
        plain = lambda x: re.sub(r"[*`]", "", x)
        char_cm = 0.225 * font_size / 10  # bề rộng trung bình 1 ký tự
        pad_cm = 0.4
        mins, ideals = [], []
        for c in range(ncol):
            col = [plain(r[c]) if c < len(r) else "" for r in [header] + body]
            nowrap = max([len(x) for x in col[1:] if len(x) <= 16] + [0])
            word = max((len(w) for x in col for w in x.split()), default=1)
            mins.append(max(nowrap, word, 3) * char_cm + pad_cm)
            ideals.append(max(min(max(len(x) for x in col), 80) * char_cm + pad_cm, mins[-1]))
        if sum(ideals) <= width_cm:
            cm = [x * width_cm / sum(ideals) for x in ideals]
        elif sum(mins) >= width_cm:
            cm = [x * width_cm / sum(mins) for x in mins]
        else:
            extra = width_cm - sum(mins)
            need = [i - m for i, m in zip(ideals, mins)]
            cm = [m + extra * n / sum(need) for m, n in zip(mins, need)]
        weight = cm
        total_dxa = int(width_cm / 2.54 * 1440)
        widths = [int(total_dxa * w / sum(weight)) for w in weight]
        tblpr = t._tbl.tblPr
        for old in tblpr.findall(qn("w:tblW")):
            tblpr.remove(old)
        w = OxmlElement("w:tblW"); w.set(qn("w:w"), str(sum(widths))); w.set(qn("w:type"), "dxa")
        tblpr.append(w)
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed")
        tblpr.append(lay)
        grid = t._tbl.tblGrid
        for k, gc in enumerate(grid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(widths[k]))
        for row in t.rows:
            for k, cell in enumerate(row.cells):
                cell.width = Cm(widths[k] / 1440 * 2.54)
        for r, row in enumerate([header] + body):
            for c in range(len(header)):
                txt = row[c] if c < len(row) else ""
                cell = t.cell(r, c)
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.1
                p.alignment = aligns[c] if c < len(aligns) else WD_ALIGN_PARAGRAPH.LEFT
                add_inline(p, txt, size=font_size, bold=(r == 0))
                if r == 0:
                    shade(cell, "D9E2F3")
        trpr = t.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trpr.append(th)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return t

    def image(self, rel: str):
        path = (self.md_dir / rel).resolve()
        with Image.open(path) as im:
            w, h = im.size
        width = TEXT_WIDTH_CM if h / w < 0.7 else min(TEXT_WIDTH_CM, 12.0)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(path), width=Cm(width))

    def code(self, lines: list[str]):
        for i, line in enumerate(lines):
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_after = Pt(0) if i < len(lines) - 1 else Pt(8)
            pf.line_spacing = 1.0
            pf.left_indent = Cm(0.3)
            shade(p, "F2F2F2")
            run = p.add_run(line if line else " ")
            run.font.name, run.font.size = MONO, Pt(9)
            set_fonts(run._r, MONO)

    def bullet(self, text: str, level: int):
        self.para(text, style="List Bullet 2" if level else "List Bullet", after=3)

    def numbered(self, num: str, text: str):
        p = self.para(f"{num} {text}", after=3)
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.6)

    # --- header/footer ---
    def setup_sections(self, cover, front, body):
        for s in (front, body):
            s.header.is_linked_to_previous = False
            s.footer.is_linked_to_previous = False
        cover.different_first_page_header_footer = False
        # bìa: không header/footer (để trống)
        for part in (cover.header, cover.footer):
            part.paragraphs[0].text = ""
        # phần đầu: số trang La Mã
        f = front.footer.paragraphs[0]
        f.text = ""
        f.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_field(f, "PAGE", "i")
        front.header.paragraphs[0].text = ""
        page_numbering(front, "lowerRoman", 1)
        # thân bài
        h = body.header.paragraphs[0]
        h.text = ""
        run = h.add_run(HEADER_TEXT)
        run.italic, run.font.size = True, Pt(10)
        bottom_border(h, "999999", 4)
        f = body.footer.paragraphs[0]
        f.text = ""
        f.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_field(f, "PAGE", "1")
        page_numbering(body, "decimal", 1)


def fill_mssv(text: str, mssv_file: Path | None) -> str:
    if not mssv_file:
        return text
    with mssv_file.open(encoding="utf-8") as f:
        rows = {r[0].strip(): r[1].strip() for r in csv.reader(f) if len(r) >= 2}
    out = []
    for line in text.splitlines():
        for name, mssv in rows.items():
            if f"| {name} |" in line:
                line = line.replace(PLACEHOLDER, mssv)
        out.append(line)
    return "\n".join(out)


def build(md_path: Path, out: Path, mssv: Path | None) -> None:
    text = fill_mssv(md_path.read_text(encoding="utf-8"), mssv)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    lines = text.splitlines()
    B = Builder(md_path.parent)
    doc = B.doc

    # ---- bìa ----
    i = 0
    while not lines[i].startswith("<div class=\"cover\""):
        i += 1
    i += 1
    cover_rows: list[str] = []
    first = True
    while not lines[i].startswith("</div>"):
        line = lines[i].strip()
        if line.startswith("|"):
            cover_rows.append(line)
        elif line.startswith("# "):
            B.para(line[2:], align=WD_ALIGN_PARAGRAPH.CENTER, size=22, bold=True, after=12).runs[0].font.color.rgb = NAVY
        elif line:
            if line.endswith("<br>"):  # gộp 2 dòng tên trường
                line = line + " " + lines[i + 1].strip()
                i += 1
            size = 13 if first else 12
            p = B.para(line, align=WD_ALIGN_PARAGRAPH.CENTER, size=size, after=10)
            if first:
                p.paragraph_format.space_before = Pt(0)
                first = False
            if line.startswith("TP."):
                p.paragraph_format.space_before = Pt(36)
        elif cover_rows:
            B.table(cover_rows, font_size=11)
            cover_rows = []
        i += 1
    if cover_rows:
        B.table(cover_rows, font_size=11)
    i += 1

    # ---- phần đầu: mục lục + danh mục hình ----
    front = doc.add_section(WD_SECTION.NEW_PAGE)
    p = B.para("MỤC LỤC", align=WD_ALIGN_PARAGRAPH.CENTER, size=16, bold=True, after=12)
    p.runs[0].font.color.rgb = NAVY
    add_field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u', "Bấm chuột phải → Update Field (hoặc F9) để cập nhật mục lục.")
    p = B.para("DANH MỤC HÌNH", align=WD_ALIGN_PARAGRAPH.CENTER, size=16, bold=True, after=12)
    p.paragraph_format.page_break_before = True
    p.runs[0].font.color.rgb = NAVY
    add_field(doc.add_paragraph(), 'TOC \\h \\z \\t "Caption,1"', "Bấm chuột phải → Update Field (hoặc F9) để cập nhật danh mục hình.")

    body = doc.add_section(WD_SECTION.NEW_PAGE)
    B.setup_sections(doc.sections[0], front, body)

    # ---- thân bài ----
    first_h1 = True
    skip_toc = False
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s.startswith("## Mục lục"):
            skip_toc = True
            i += 1
            continue
        if skip_toc:
            if s != "---":
                i += 1
                continue
            skip_toc = False
        if s.startswith("```"):
            buf = []
            i += 1
            while not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            B.code(buf)
        elif s == "---" or not s:
            pass
        elif s.startswith("## "):
            B.heading(s[3:], 1, page_break=not first_h1)
            first_h1 = False
        elif s.startswith("### "):
            B.heading(s[4:], 2)
        elif s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            B.table(rows)
            continue
        elif m := re.match(r"!\[[^\]]*\]\(([^)]+)\)", s):
            B.image(m.group(1))
        elif m := re.match(r"^\*(Hình [^*]+)\*\s*(.*)$", s):
            B.para(m.group(1), style="Caption")
            if m.group(2):
                B.para(m.group(2))
        elif m := re.match(r"^(\s*)[-*] (.*)$", line):
            B.bullet(m.group(2), 1 if len(m.group(1)) >= 2 else 0)
        elif m := re.match(r"^(\s*)(\d+\.) (.*)$", line):
            B.numbered(m.group(2), m.group(3))
        else:
            B.para(s)
        i += 1

    settings = doc.settings.element
    upd = OxmlElement("w:updateFields"); upd.set(qn("w:val"), "true")
    settings.append(upd)
    doc.core_properties.title = "Phân loại cảm xúc review phim IMDb bằng LSTM"
    doc.core_properties.author = "Nhóm 1"
    doc.save(out)


def update_with_word(docx: Path) -> Path:
    """Cập nhật mục lục qua COM (Word hoặc WPS) rồi xuất PDF."""
    import win32com.client  # type: ignore

    app = win32com.client.Dispatch("Word.Application")
    app.Visible = False
    try:
        d = app.Documents.Open(str(docx.resolve()))
        for k in range(1, d.TablesOfContents.Count + 1):
            d.TablesOfContents(k).Update()
        d.Fields.Update()
        for k in range(1, d.TablesOfContents.Count + 1):
            d.TablesOfContents(k).Update()
        d.Save()
        pdf = docx.with_suffix(".pdf")
        try:
            d.ExportAsFixedFormat(str(pdf.resolve()), 17)  # 17 = PDF
        except Exception:
            print(f"Không xuất được PDF: {pdf} đang mở ở chương trình khác? Đóng file rồi chạy lại.")
            pdf = None
        d.Close(False)
        return pdf
    finally:
        try:
            app.Quit()
        except Exception:  # WPS đôi khi đóng trước khi trả lời COM
            pass


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows không in được tiếng Việt
    ap = argparse.ArgumentParser()
    ap.add_argument("md", type=Path)
    ap.add_argument("--mssv", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--update", action="store_true", help="cập nhật mục lục + xuất PDF bằng Word/WPS")
    args = ap.parse_args()
    out = args.out or args.md.with_suffix(".docx")
    build(args.md, out, args.mssv)
    print(f"DOCX: {out}")
    if args.update:
        pdf = update_with_word(out)
        print(f"Đã cập nhật mục lục trong {out}")
        if pdf:
            print(f"PDF:  {pdf}")


if __name__ == "__main__":
    main()
