"""Khối nội dung trung gian -> HTML hoặc PDF (một nguồn, hai định dạng, không hard-code số liệu).

Block là tuple:
    ("h1"|"h2"|"h3", text) | ("p", text) | ("bullets", [text, ...])
    ("table", header_list, rows_list) | ("img", path, caption) | ("note", text)
"""

import base64
import html
from pathlib import Path
from typing import Any, List, Sequence, Union

Block = Sequence[Any]
CSS = """body{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#1b1f23;line-height:1.55}
table{border-collapse:collapse;margin:.8rem 0;font-size:.92rem}th,td{border:1px solid #c9d1d9;padding:.35rem .7rem;text-align:left}
th{background:#f0f3f6}figure{margin:1rem 0}figure img{max-width:100%}figcaption{font-size:.85rem;color:#57606a}
.note{background:#fff4e5;border-left:4px solid #ed6c02;padding:.5rem .9rem;margin:.8rem 0}"""


def _img_src(path: Union[str, Path]) -> str:
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def render_html(blocks: List[Block], title: str) -> str:
    e = html.escape
    out = [f"<!doctype html><html lang='vi'><head><meta charset='utf-8'><title>{e(title)}</title>"
           f"<style>{CSS}</style></head><body>"]
    for b in blocks:
        kind = b[0]
        if kind in ("h1", "h2", "h3"):
            out.append(f"<{kind}>{e(b[1])}</{kind}>")
        elif kind == "p":
            out.append(f"<p>{e(b[1])}</p>")
        elif kind == "note":
            out.append(f"<div class='note'>{e(b[1])}</div>")
        elif kind == "bullets":
            out.append("<ul>" + "".join(f"<li>{e(str(x))}</li>" for x in b[1]) + "</ul>")
        elif kind == "table":
            head = "".join(f"<th>{e(str(h))}</th>" for h in b[1])
            rows = "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in r) + "</tr>" for r in b[2])
            out.append(f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>")
        elif kind == "img":
            out.append(f"<figure><img alt='{e(b[2])}' src='{_img_src(b[1])}'><figcaption>{e(b[2])}</figcaption></figure>")
        else:
            raise ValueError(f"Unknown block type: {kind}")
    out.append("</body></html>")
    return "\n".join(out)


def render_pdf(blocks: List[Block], path: Union[str, Path], title: str) -> Path:
    """PDF bằng reportlab, font DejaVu (đi kèm matplotlib) để hiển thị tiếng Việt có dấu."""
    import matplotlib
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from reportlab.lib.utils import ImageReader

    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, f in (("DejaVu", "DejaVuSans.ttf"), ("DejaVu-Bold", "DejaVuSans-Bold.ttf")):
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, str(fonts / f)))
    base = getSampleStyleSheet()
    st = {
        "p": ParagraphStyle("p", parent=base["BodyText"], fontName="DejaVu", fontSize=9.5, leading=14),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="DejaVu-Bold", fontSize=18, leading=22),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="DejaVu-Bold", fontSize=14, leading=18),
        "h3": ParagraphStyle("h3", parent=base["Heading3"], fontName="DejaVu-Bold", fontSize=11.5, leading=15),
        "cell": ParagraphStyle("cell", fontName="DejaVu", fontSize=8, leading=10),
        "cap": ParagraphStyle("cap", fontName="DejaVu", fontSize=8, leading=10, textColor=colors.grey),
        "note": ParagraphStyle("note", parent=base["BodyText"], fontName="DejaVu", fontSize=9, leading=13,
                               backColor=colors.HexColor("#fff4e5"), borderPadding=5),
    }
    esc = html.escape
    story: list = []
    width = A4[0] - 4 * cm
    for b in blocks:
        kind = b[0]
        if kind in ("h1", "h2", "h3", "p", "note"):
            story.append(Paragraph(esc(b[1]), st[kind]))
            story.append(Spacer(1, 4))
        elif kind == "bullets":
            for x in b[1]:
                story.append(Paragraph("• " + esc(str(x)), st["p"]))
            story.append(Spacer(1, 4))
        elif kind == "table":
            data = [[Paragraph(f"<b>{esc(str(h))}</b>", st["cell"]) for h in b[1]]]
            data += [[Paragraph(esc(str(c)), st["cell"]) for c in r] for r in b[2]]
            t = Table(data, repeatRows=1, hAlign="LEFT")
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0f3f6")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story += [t, Spacer(1, 6)]
        elif kind == "img":
            iw, ih = ImageReader(str(b[1])).getSize()
            w = min(width, 14 * cm)
            story += [Image(str(b[1]), width=w, height=w * ih / iw),
                      Paragraph(esc(b[2]), st["cap"]), Spacer(1, 6)]
        else:
            raise ValueError(f"Unknown block type: {kind}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(path), pagesize=A4, title=title, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=2 * cm, bottomMargin=2 * cm).build(story)
    return path
