"""Báo cáo cuối: HTML + PDF tổng hợp từ artifact thật (audit, metrics, history). Không hard-code kết quả."""

from pathlib import Path
from typing import List, Tuple, Union

from .blocks import Block, render_html, render_pdf
from .data_report import data_blocks
from .model_report import model_blocks

TITLE = "Sentiment Analysis with LSTM - IMDb Movie Reviews"


def intro_blocks() -> List[Block]:
    return [
        ("h1", TITLE),
        ("h2", "1. Bài toán và phạm vi"),
        ("p", "Phân loại nhị phân cảm xúc (positive/negative) của review phim IMDb. Mô hình chính: "
              "Embedding + LSTM + Dense (Linear). Mở rộng: GRU, Bidirectional LSTM, GloVe. Baseline: "
              "TF-IDF + Logistic Regression."),
        ("p", "Dữ liệu: IMDb Large Movie Review Dataset (Maas et al., 2011), https://ai.stanford.edu/~amaas/data/sentiment/. "
              "25.000 review train và 25.000 review test có nhãn; validation tách phân tầng từ train (seed cố định). "
              "Vocabulary và TF-IDF chỉ fit trên phần train."),
    ]


def limitation_blocks() -> List[Block]:
    return [
        ("h2", "4. Hạn chế"),
        ("bullets", [
            "Tokenizer theo regex, không xử lý lỗi chính tả; từ hiếm thành <UNK>.",
            "Review dài bị cắt ở max_length nên có thể mất phần kết luận của review.",
            "Mỉa mai, phủ định phức tạp và review có cảm xúc lẫn lộn vẫn khó với mô hình.",
            "Mô hình chỉ huấn luyện trên review phim tiếng Anh; không đảm bảo hiệu quả với lĩnh vực/ngôn ngữ khác.",
            "Kết quả phụ thuộc seed và hyperparameter; mỗi cấu hình chỉ được chạy với số lần ghi trong artifact.",
        ]),
    ]


def build_final_report(reports_dir: Union[str, Path] = "reports") -> Tuple[Path, Path]:
    reports_dir = Path(reports_dir)
    out_dir = reports_dir / "final_report"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = data_blocks(reports_dir / "data_audit")
    data[0] = ("h2", "2. Dữ liệu")
    model = model_blocks(reports_dir, out_dir)
    model[0] = ("h2", "3. Mô hình và kết quả thực nghiệm")
    blocks = intro_blocks() + data + model + limitation_blocks()
    html_path = out_dir / "final_report.html"
    html_path.write_text(render_html(blocks, TITLE), encoding="utf-8")
    pdf_path = render_pdf(blocks, out_dir / "final_report.pdf", TITLE)
    return html_path, pdf_path
