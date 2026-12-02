#!/usr/bin/env python3
"""Assemble the thesis Markdown chapters into one DOCX.

The chapters are the deliverable; this script only lays them out. It parses the subset
of Markdown actually used in ``cloud-gpu/thesis/``: headings, paragraphs, bullet lists,
numbered lists, pipe tables, images, fenced code and bold/italic/code inline spans.

Nothing here recomputes a number. If a number is wrong, it is wrong in the Markdown,
which is the file that is reviewed.

    python cloud-gpu/scripts/build_thesis_docx.py \
        --out "cloud-gpu/DualAMP_硕士论文_2026-12-02.docx"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path("/home/user/rea")
THESIS = ROOT / "cloud-gpu" / "thesis"
FIGDIR = ROOT / "cloud-gpu" / "figures"

# Order matters: this is the reading order of the document.
CHAPTERS = [
    ("ch1_intro.md", "摘要与第 1 章"),
    ("ch2_related.md", "第 2 章"),
    ("ch3_method.md", "第 3 章"),
    ("ch4_results.md", "第 4 章"),
    ("ch5_discussion.md", "第 5 章"),
    ("ch6_conclusion.md", "第 6 章"),
    ("refs.md", "参考文献"),
    ("appendix.md", "附录"),
]

INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`|\$[^$]+?\$)")


def set_cjk_font(doc, name="宋体", size=10.5):
    style = doc.styles["Normal"]
    style.font.name = name
    style.font.size = Pt(size)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name)
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")


ESCAPES = (("\\_", "_"), ("\\*", "*"), ("\\#", "#"), ("\\|", "|"))


def _unescape(text: str) -> str:
    for src, dst in ESCAPES:
        text = text.replace(src, dst)
    return text


def add_runs(paragraph, text: str) -> None:
    """Emit inline spans with formatting; strip the markers from the output."""
    for chunk in INLINE.split(text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            run = paragraph.add_run(_unescape(chunk[2:-2]))
            run.bold = True
        elif chunk.startswith("`") and chunk.endswith("`") and len(chunk) > 2:
            run = paragraph.add_run(chunk[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        elif chunk.startswith("$") and chunk.endswith("$") and len(chunk) > 2:
            run = paragraph.add_run(chunk[1:-1])
            run.italic = True
        elif chunk.startswith("*") and chunk.endswith("*") and len(chunk) > 2:
            run = paragraph.add_run(_unescape(chunk[1:-1]))
            run.italic = True
        else:
            paragraph.add_run(_unescape(chunk))


def flush_table(doc, rows: list[list[str]]) -> None:
    if not rows:
        return
    body = [r for r in rows if not re.fullmatch(r"[\s|:\-]+", "|".join(r))]
    if not body:
        return
    header, rest = body[0], body[1:]
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    for i, text in enumerate(header):
        cell = table.rows[0].cells[i]
        cell.text = ""
        add_runs(cell.paragraphs[0], text)
        for run in cell.paragraphs[0].runs:
            run.bold = True
            run.font.size = Pt(9)
        tcpr = cell._tc.get_or_add_tcPr()
        shd = tcpr.makeelement(qn("w:shd"), {qn("w:val"): "clear", qn("w:fill"): "E8EEF7"})
        tcpr.append(shd)
    for row in rest:
        cells = table.add_row().cells
        for i, text in enumerate(row[: len(header)]):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], text)
            for run in cells[i].paragraphs[0].runs:
                run.font.size = Pt(9)
    doc.add_paragraph()


def render(doc: Document, text: str, fig_warnings: list[str]) -> None:
    lines = text.splitlines()
    i = 0
    table_buf: list[list[str]] = []
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            table_buf.append(cells)
            i += 1
            continue
        if table_buf:
            flush_table(doc, table_buf)
            table_buf = []

        if stripped.startswith("```"):
            i += 1
            block = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            run = p.add_run("\n".join(block))
            run.font.name = "Consolas"
            run.font.size = Pt(8.5)
            p.paragraph_format.left_indent = Cm(0.6)
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            title = stripped[level:].strip()
            if not (level == 1 and title.replace('"', "“").startswith("DualAMP")):
                doc.add_heading(title, level=min(level, 4))
            i += 1
            continue

        m = re.match(r"^!\[.*?\]\((.*?)\)", stripped)
        if m:
            rel = m.group(1)
            path = (THESIS / rel) if not Path(rel).is_absolute() else Path(rel)
            if not path.exists():
                path = FIGDIR / Path(rel).name
            if path.exists():
                doc.add_picture(str(path), width=Cm(15))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                fig_warnings.append(rel)
                doc.add_paragraph(f"[图缺失：{rel}]")
            i += 1
            continue

        if re.match(r"^[-*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            ordered = bool(re.match(r"^\d+\.\s+", stripped))
            body = [re.sub(r"^(?:[-*]|\d+\.)\s+", "", stripped)]
            i += 1
            # Markdown wraps list items over indented lines; they belong to the item.
            while i < len(lines) and lines[i].startswith(("  ", "\t")) and lines[i].strip():
                body.append(lines[i].strip())
                i += 1
            add_runs(doc.add_paragraph(style="List Number" if ordered else "List Bullet"),
                     " ".join(body))
            continue

        if not stripped or set(stripped) <= {"-", "—"} and len(stripped) >= 3:
            i += 1
            continue

        # continue a wrapped paragraph: join following non-blank, non-structural lines
        para = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith(("#", "|", "!", "```"))
                    or re.match(r"^[-*]\s+", nxt) or re.match(r"^\d+\.\s+", nxt)):
                break
            para.append(nxt)
            i += 1
        add_runs(doc.add_paragraph(), " ".join(para))

    if table_buf:
        flush_table(doc, table_buf)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    doc = Document()
    set_cjk_font(doc)
    for section in doc.sections:
        section.left_margin = section.right_margin = Cm(2.4)
        section.top_margin = section.bottom_margin = Cm(2.2)

    title = doc.add_heading("DualAMP：一个能区分“读组成”与“读排列”的抗菌肽评测协议", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run("硕士学位论文草稿　·　2026-12-02　·　v6.2 结果 + v7 预注册对照实验")
    r.font.size = Pt(11)

    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rn = note.add_run(
        "全部数字可从 https://github.com/shaohuawen03-cyber/rea 的 cloud-gpu/results/ "
        "追溯；每条结果表下标注了所依据的 JSON 文件。"
    )
    rn.font.size = Pt(9)
    rn.italic = True

    fig_warnings: list[str] = []
    for idx, (fname, _label) in enumerate(CHAPTERS):
        path = THESIS / fname
        if not path.exists():
            print(f"missing chapter: {path}")
            continue
        if idx == 1:
            doc.add_page_break()
        render(doc, path.read_text(encoding="utf-8"), fig_warnings)

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    if fig_warnings:
        print("figures not found for: " + ", ".join(fig_warnings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
