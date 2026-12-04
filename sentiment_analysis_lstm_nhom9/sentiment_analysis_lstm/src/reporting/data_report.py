"""Báo cáo dữ liệu: dựng từ reports/data_audit/{data_audit.json, data_profile.json, *.png}."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .blocks import Block, render_html

IMAGES = (("class_balance.png", "Phân bố nhãn theo split"),
          ("length_distribution.png", "Phân bố độ dài review (train)"),
          ("top_words.png", "Từ phổ biến theo lớp (train)"))


def load_data_artifacts(audit_dir: Union[str, Path]) -> Optional[Dict[str, Any]]:
    d = Path(audit_dir)
    audit_p, prof_p = d / "data_audit.json", d / "data_profile.json"
    if not audit_p.exists():
        return None
    return {"dir": d, "audit": json.loads(audit_p.read_text(encoding="utf-8")),
            "profile": json.loads(prof_p.read_text(encoding="utf-8")) if prof_p.exists() else None}


def data_blocks(audit_dir: Union[str, Path]) -> List[Block]:
    art = load_data_artifacts(audit_dir)
    blocks: List[Block] = [("h2", "Dữ liệu")]
    if art is None:
        return blocks + [("note", "Chưa có artifact audit. Chạy: python scripts/run_data_audit.py")]
    audit, prof, d = art["audit"], art["profile"], art["dir"]
    blocks.append(("p", f"Kết quả audit: {audit['overall']}"
                        + (" (chế độ subset - không phải toàn bộ IMDb)" if audit.get("subset_mode") else "")
                        + f". Thư mục dữ liệu: {audit['root']}."))
    blocks.append(("table", ["Kiểm tra", "Trạng thái", "Chi tiết"],
                   [[c["name"], c["status"], c["detail"]] for c in audit["checks"]]))
    if prof:
        rows = []
        for split, classes in prof["splits"].items():
            for label, s in classes.items():
                rows.append([split, label, s["count"], s["length_mean"], s["length_median"],
                             s["length_p95"], s["html_tag_rate"]])
        blocks.append(("h3", "Thống kê độ dài review (số token)"))
        blocks.append(("table", ["Split", "Lớp", "Số review", "TB", "Trung vị", "p95", "Tỉ lệ có thẻ HTML"], rows))
        cov = prof.get("max_length_coverage")
        if cov:
            blocks.append(("p", f"Với max_length={cov['max_length']}, {cov['truncated_rate']:.1%} review train bị cắt."))
    for fname, caption in IMAGES:
        if (d / fname).exists():
            blocks.append(("img", d / fname, caption))
    return blocks


def build_data_report(audit_dir: Union[str, Path] = "reports/data_audit",
                      out_path: Optional[Union[str, Path]] = None) -> Path:
    out = Path(out_path) if out_path else Path(audit_dir) / "data_report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html([("h1", "Báo cáo dữ liệu IMDb")] + data_blocks(audit_dir), "Data report"),
                   encoding="utf-8")
    return out
