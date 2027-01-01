#!/usr/bin/env python3
"""Build the AD thesis plan DOCX from cloud-gpu/thesis_ad/00_方案总纲.md.

Kept in the repo rather than in /tmp: the previous version was lost to a sandbox
rollback and had to be rewritten from memory, which is exactly the kind of avoidable
loss a one-command rebuild prevents.

The Markdown subset handled is deliberately small and explicit - headings, tables,
blockquotes, bullets, numbered lists, **bold**, `code`, and horizontal rules. Anything
else is passed through as a plain paragraph, so a syntax the converter does not know
degrades to readable text instead of disappearing.

    python build_ad_plan_docx.py                 # write the .docx next to the .md
    python build_ad_plan_docx.py --check         # verify content, do not rewrite
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: F401  (kept for future use)
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "cloud-gpu/thesis_ad/00_方案总纲.md"
OUT = ROOT / "cloud-gpu/thesis_ad/DualAMP_AD_技术方案与证据链_2026-12-05.docx"

#: strings that must survive conversion; a missing one means the converter dropped a
#: section, which is the failure mode that matters for a document people will cite
REQUIRED = [
    "第一部分", "第二部分", "第三部分", "第四部分", "第五部分", "第六部分",
    "第七部分", "第八部分", "第九部分",
    "0.3746", "0.96–0.97", "12,665,622", "2,033,511", "2,032,320",
    "ANCOM-BC2", "异构集成", "MCL-AMP", "答辩",
    "0.9224", "15,381", "RUNBOOK", "leanrea", "断点续跑",
    "生态关联", "13 aa", "95% identity", "6,009,092", "1,225,154",
    "预实验", "待检验",
]


def add_runs(par, text: str) -> None:
    """Emit text with **bold** and `code` spans honoured."""
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = par.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = par.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        else:
            par.add_run(part)


def build() -> Document:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    for section in doc.sections:
        section.top_margin = section.bottom_margin = Cm(2.2)
        section.left_margin = section.right_margin = Cm(2.4)

    lines = SRC.read_text(encoding="utf-8").split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue

        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            if rows:
                table = doc.add_table(rows=len(rows), cols=len(rows[0]))
                table.style = "Table Grid"
                for ri, row in enumerate(rows):
                    for ci in range(min(len(row), len(rows[0]))):
                        cell = table.cell(ri, ci)
                        cell.text = ""
                        par = cell.paragraphs[0]
                        add_runs(par, row[ci])
                        for run in par.runs:
                            run.font.size = Pt(9)
                            if ri == 0:
                                run.bold = True
            continue

        if line.startswith("# "):
            add_runs(doc.add_heading(level=0), line[2:])
        elif line.startswith("## "):
            add_runs(doc.add_heading(level=1), line[3:])
        elif line.startswith("### "):
            add_runs(doc.add_heading(level=2), line[4:])
        elif line.startswith("> "):
            par = doc.add_paragraph()
            par.paragraph_format.left_indent = Cm(0.6)
            add_runs(par, line[2:])
            for run in par.runs:
                run.italic = True
                run.font.color.rgb = RGBColor(0x40, 0x40, 0x40)
        elif re.match(r"^\d+\. ", line):
            add_runs(doc.add_paragraph(style="List Number"), re.sub(r"^\d+\. ", "", line))
        elif line.startswith("- "):
            add_runs(doc.add_paragraph(style="List Bullet"), line[2:])
        elif line.startswith("---"):
            doc.add_paragraph()
        else:
            add_runs(doc.add_paragraph(), line)
        i += 1
    return doc


def check(path: Path) -> int:
    doc = Document(path)
    text = "\n".join(p.text for p in doc.paragraphs)
    text += "\n" + "\n".join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    missing = [k for k in REQUIRED if k not in text]
    print(f"{path.name}: {len(doc.paragraphs)} paragraphs, {len(doc.tables)} tables, "
          f"{path.stat().st_size:,} bytes")
    if missing:
        print("MISSING:", ", ".join(missing))
        return 1
    print(f"all {len(REQUIRED)} required strings present")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if not args.check:
        if not SRC.exists():
            print(f"source not found: {SRC}")
            return 2
        doc = build()
        doc.save(OUT)
        print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")
    return check(OUT)


if __name__ == "__main__":
    sys.exit(main())
