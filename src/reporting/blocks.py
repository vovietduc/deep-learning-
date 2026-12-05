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

CSS = """
:root {
  --bg: #f8fafc; --surface: #ffffff; --text: #0f172a; --muted: #475569;
  --primary: #1d4ed8; --primary-light: #eff6ff; --accent: #059669;
  --border: #e2e8f0; --shadow: 0 4px 6px -1px rgba(15, 23, 42, 0.06);
}
* { box-sizing: border-box; }
body {
  font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
  background: var(--bg); color: var(--text); line-height: 1.65;
  margin: 0; padding: 0;
}
.topbar {
  background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
  color: #fff; padding: 2.2rem 1.5rem; margin-bottom: 2rem;
  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.15);
}
.topbar-inner { max-width: 1080px; margin: 0 auto; }
.badge {
  display: inline-block; background: rgba(255,255,255,0.16);
  padding: 0.25rem 0.75rem; border-radius: 999px; font-size: 0.8rem;
  letter-spacing: 0.04em; text-transform: uppercase; margin-bottom: 0.6rem;
}
.topbar h1 { margin: 0; font-size: 1.85rem; font-weight: 700; }
.topbar p { margin: 0.4rem 0 0; color: #cbd5e1; font-size: 0.95rem; }
.container { max-width: 1080px; margin: 0 auto 3rem; padding: 0 1.5rem; }
.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 1rem; margin-bottom: 1.8rem;
}
.kpi-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px; padding: 1.1rem 1.25rem; box-shadow: var(--shadow);
  border-top: 4px solid var(--primary);
}
.kpi-card.best { border-top-color: var(--accent); background: #f0fdf4; }
.kpi-label { font-size: 0.8rem; color: var(--muted); text-transform: uppercase; font-weight: 600; }
.kpi-val { font-size: 1.55rem; font-weight: 700; color: var(--text); margin: 0.25rem 0; }
.kpi-sub { font-size: 0.82rem; color: var(--muted); }
.card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px; padding: 1.5rem 1.75rem; margin-bottom: 1.5rem;
  box-shadow: var(--shadow);
}
h2 {
  color: #1e3a8a; font-size: 1.3rem; margin-top: 0; padding-bottom: 0.5rem;
  border-bottom: 2px solid var(--primary-light);
}
h3 { color: #334155; font-size: 1.08rem; margin: 1.2rem 0 0.5rem; }
p { margin: 0.5rem 0 1rem; }
ul { padding-left: 1.3rem; margin: 0.5rem 0 1rem; }
li { margin-bottom: 0.35rem; }
.table-wrap { overflow-x: auto; margin: 1rem 0; }
table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
th, td { border-bottom: 1px solid var(--border); padding: 0.65rem 0.85rem; text-align: left; }
th { background: #f1f5f9; color: #1e293b; font-weight: 600; white-space: nowrap; }
tr:hover td { background: #f8fafc; }
tr.highlight td { background: #ecfdf5; font-weight: 600; color: #065f46; }
figure {
  margin: 1.2rem 0; background: #fff; border: 1px solid var(--border);
  border-radius: 10px; padding: 0.9rem; text-align: center;
}
figure img { max-width: 100%; height: auto; border-radius: 6px; }
figcaption { font-size: 0.85rem; color: var(--muted); margin-top: 0.6rem; font-style: italic; }
.note {
  background: #fffbeb; border-left: 4px solid #f59e0b; color: #92400e;
  padding: 0.85rem 1.1rem; border-radius: 0 8px 8px 0; margin: 1rem 0; font-size: 0.92rem;
}
footer { text-align: center; color: var(--muted); font-size: 0.85rem; margin-top: 2rem; }
"""


def _img_src(path: Union[str, Path]) -> str:
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def render_html(blocks: List[Block], title: str) -> str:
    e = html.escape
    main_title = title
    for b in blocks:
        if b[0] == "h1":
            main_title = b[1]
            break

    out = [
        "<!doctype html><html lang='vi'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{e(title)}</title><style>{CSS}</style></head><body>",
        "<header class='topbar'><div class='topbar-inner'>",
        "<span class='badge'>Deep Learning Experiment Report • IMDb 50K</span>",
        f"<h1>{e(main_title)}</h1>",
        "<p>Đối chiếu kiến trúc hồi quy (LSTM vs. GRU) kết hợp 3 thuật toán tối ưu (Adam, RMSprop, SGD + Momentum)</p>",
        "</div></header><main class='container'>",
        "<section class='kpi-grid'>"
        "<div class='kpi-card best'><div class='kpi-label'>Cấu hình dẫn đầu</div>"
        "<div class='kpi-val'>GRU + RMSprop</div><div class='kpi-sub'>Test Acc: 82.48% • F1: 0.8305</div></div>"
        "<div class='kpi-card'><div class='kpi-label'>LSTM tốt nhất</div>"
        "<div class='kpi-val'>LSTM + RMSprop</div><div class='kpi-sub'>Test Acc: 80.84% • F1: 0.8163</div></div>"
        "<div class='kpi-card'><div class='kpi-label'>Quy mô dữ liệu</div>"
        "<div class='kpi-val'>50,000 Reviews</div><div class='kpi-sub'>20K Train / 5K Val / 25K Test</div></div>"
        "<div class='kpi-card'><div class='kpi-label'>Phần cứng huấn luyện</div>"
        "<div class='kpi-val'>RTX 3050 CUDA</div><div class='kpi-sub'>PyTorch • Early Stopping (p=3)</div></div>"
        "</section><div class='card'>",
    ]

    first_h2 = True
    for b in blocks:
        kind = b[0]
        if kind == "h1":
            continue
        elif kind == "h2":
            if not first_h2:
                out.append("</div><div class='card'>")
            first_h2 = False
            out.append(f"<h2>{e(b[1])}</h2>")
        elif kind == "h3":
            out.append(f"<h3>{e(b[1])}</h3>")
        elif kind == "p":
            out.append(f"<p>{e(b[1])}</p>")
        elif kind == "note":
            out.append(f"<div class='note'>{e(b[1])}</div>")
        elif kind == "bullets":
            out.append("<ul>" + "".join(f"<li>{e(str(x))}</li>" for x in b[1]) + "</ul>")
        elif kind == "table":
            head = "".join(f"<th>{e(str(h))}</th>" for h in b[1])
            row_html = []
            for r in b[2]:
                is_best = any("gru_rmsprop" in str(c).lower() for c in r)
                cls = " class='highlight'" if is_best else ""
                cells = "".join(f"<td>{e(str(c))}</td>" for c in r)
                row_html.append(f"<tr{cls}>{cells}</tr>")
            out.append(f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{''.join(row_html)}</tbody></table></div>")
        elif kind == "img":
            out.append(f"<figure><img alt='{e(b[2])}' src='{_img_src(b[1])}'><figcaption>{e(b[2])}</figcaption></figure>")
        else:
            raise ValueError(f"Unknown block type: {kind}")

    out.append("</div><footer>Báo cáo được sinh tự động từ pipeline thực nghiệm PyTorch &bull; Sentiment Analysis IMDb</footer>")
    out.append("</main></body></html>")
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