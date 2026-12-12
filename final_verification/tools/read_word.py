"""Read the report OOXML, including red runs split by Word formatting."""
import argparse
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET

from common import EVIDENCE, csv_write, digest, write

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("docx", type=Path)
args = parser.parse_args()
report = args.docx
runs, paragraphs, parts, components = [], [], [], []
with ZipFile(report) as doc:
    styles = ET.fromstring(doc.read("word/styles.xml"))
    style_by_id = {s.get(W+"styleId"): s for s in styles.findall(W+"style")}

    def inherited_color(style_id):
        seen = set()
        while style_id in style_by_id and style_id not in seen:
            seen.add(style_id)
            s = style_by_id[style_id]
            color = s.find(f"{W}rPr/{W}color")
            if color is not None:
                return color
            parent = s.find(W+"basedOn")
            style_id = parent.get(W+"val") if parent is not None else None
        return None

    def red(value):
        if len(value) != 6 or any(c not in "0123456789ABCDEF" for c in value):
            return False
        r, g, b = (int(value[i:i+2], 16) for i in (0, 2, 4))
        return r >= 112 and r >= g + 36 and r >= b + 30 and g <= 120 and b <= 120

    for part in doc.namelist():
        if not (part.startswith(("word/document", "word/header", "word/footer", "word/footnotes",
                                  "word/endnotes", "word/comments")) and part.endswith(".xml")):
            continue
        root = ET.fromstring(doc.read(part))
        parts.append(part)
        section = ""
        components.append(dict(part=part, paragraphs=sum(1 for _ in root.iter(W+"p")),
                               tables=sum(1 for _ in root.iter(W+"tbl")),
                               equation_spans=sum(1 for _ in root.iter(M+"oMath")),
                               equation_paragraphs=sum(1 for _ in root.iter(M+"oMathPara"))))
        parents = {child: node for node in root.iter() for child in node}
        for index, p in enumerate(root.iter(W+"p"), 1):
            text = "".join(x.text or "" for x in p.iter() if x.tag in (W+"t", M+"t"))
            sty = p.find(f"{W}pPr/{W}pStyle")
            style = sty.get(W+"val", "") if sty is not None else ""
            if text.strip() and (style.lower().startswith("heading") or style.lower().startswith("title")):
                section = text.strip()
            location = "paragraph"
            ancestor = parents.get(p)
            while ancestor is not None:
                if ancestor.tag == W+"tc":
                    location = "table cell"
                    break
                ancestor = parents.get(ancestor)
            if text.strip():
                paragraphs.append(f"{part} p{index} [{style} / {location}] {text}")
            for k, r in enumerate(p.iter(W+"r"), 1):
                r_text = "".join(x.text or "" for x in r.iter(W+"t"))
                if not r_text:
                    continue
                direct = r.find(f"{W}rPr/{W}color")
                rstyle = r.find(f"{W}rPr/{W}rStyle")
                color = direct
                if color is None and rstyle is not None:
                    color = inherited_color(rstyle.get(W+"val"))
                if color is None:
                    color = inherited_color(style)
                value = color.get(W+"val", "").upper() if color is not None else ""
                if red(value):
                    runs.append(dict(red_id=f"R{len(runs)+1:03}", part=part, paragraph=index, run=k,
                                     location=location, style=style, section=section, color=value,
                                     run_text=r_text, paragraph_text=text))
csv_write("word_red_runs", runs)
(EVIDENCE / "word_extraction.txt").write_text("\n".join(paragraphs) + "\n", encoding="utf-8")
write(EVIDENCE / "word_document.json", dict(file=report.name, sha256=digest(report), parts=parts,
                                            red_runs=len(runs), distinct_red_paragraphs=len({(r['part'],r['paragraph']) for r in runs}),
                                            components=components))
print(f"{report.name}: {len(runs)} red runs, {len(paragraphs)} text paragraphs, {len(parts)} OOXML parts")
