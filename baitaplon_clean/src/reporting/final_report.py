"""Báo cáo tổng hợp: dữ liệu + so sánh mô hình + phân tích lỗi + giới hạn -> HTML và PDF."""

from pathlib import Path
from typing import List, Optional, Tuple, Union

from .blocks import Block, render_html, render_pdf
from .data_report import data_blocks
from .model_report import model_blocks

LIMITATIONS = [
    "Chỉ huấn luyện và đánh giá trên văn bản tiếng Anh thuộc miền đánh giá phim IMDb (không dùng 50.000 mẫu unsup).",
    "Độ dài chuỗi cắt tối đa tại 384 token, nên một số review rất dài có thể mất thông tin phần kết.",
    "Chưa áp dụng mô hình ngôn ngữ tiền huấn luyện (như BERT/RoBERTa) để xử lý các câu mỉa mai phức tạp.",
]


def build_final_report(reports_dir: Union[str, Path] = "reports",
                       out_dir: Optional[Union[str, Path]] = None) -> Tuple[Path, Path]:
    reports_dir = Path(reports_dir)
    out = Path(out_dir) if out_dir else reports_dir / "final_report"
    out.mkdir(parents=True, exist_ok=True)
    blocks: List[Block] = [
        ("h1", "Báo cáo tổng kết — Sentiment Analysis với LSTM & So sánh Optimizer (IMDb)"),
        ("h2", "Tổng quan bài toán"),
        ("p", "Phân loại cảm xúc (Positive / Negative) trên IMDb Movie Reviews. Mô hình chính: "
              "Embedding + LSTM + Dense (Linear). Đối chứng: GRU, Bidirectional LSTM và TF-IDF + Logistic Regression; "
              "cải tiến và so sánh 3 thuật toán tối ưu: SGD + Momentum, Adam và RMSprop."),
    ]
    if (reports_dir / "data_audit" / "data_audit.json").exists():
        blocks += data_blocks(reports_dir / "data_audit")
    else:
        blocks += [("h2", "Dữ liệu"), ("note", "Chưa có kết quả audit/EDA. Chạy scripts/run_data_audit.py trước.")]
    blocks += model_blocks(reports_dir, out)
    blocks += [("h2", "Giới hạn và hướng phát triển"), ("bullets", LIMITATIONS)]

    html_path, pdf_path = out / "final_report.html", out / "final_report.pdf"
    html_path.write_text(render_html(blocks, "Final report - Sentiment Analysis LSTM"), encoding="utf-8")
    render_pdf(blocks, pdf_path, "Final report - Sentiment Analysis LSTM")
    return html_path, pdf_path