# 🎬 IMDb Movie Reviews Sentiment Analysis (PyTorch & RNNs)

Dự án xây dựng quy trình (pipeline) hoàn chỉnh cho bài toán **Phân tích cảm xúc nhị phân (Binary Sentiment Analysis)** trên bộ dữ liệu **IMDb Large Movie Review Dataset**, đối chiếu hiệu năng giữa mô hình tuyến tính truyền thống (**TF-IDF + Logistic Regression**) và các kiến trúc mạng nơ-ron hồi quy (**LSTM, GRU, BiLSTM, BiLSTM + Pre-trained GloVe**) trên nền tảng **PyTorch**.

---

## 📋 Mục Lục
1. [Tổng Quan Đề Tài & Mục Tiêu](#1-tổng-quan-đề-tài--mục-tiêu)
2. [Cấu Trúc Thư Mục Dự Án](#2-cấu-trúc-thư-mục-dự-án)
3. [Cài Đặt Môi Trường](#3-cài-đặt-môi-trường)
4. [Quy Trình Dữ Liệu & Kiểm Toán (Data Audit)](#4-quy-trình-dữ-liệu--kiểm-toán-data-audit)
5. [Hướng Dẫn Chạy & Tái Lập Thực Nghiệm](#5-hướng-dẫn-chạy--tái-lập-thực-nghiệm)
6. [Tổng Hợp Kết Quả Thực Nghiệm](#6-tổng-hợp-kết-quả-thực-nghiệm)
7. [Kiểm Thử Tự Động (Unit Tests)](#7-kiểm-thử-tự-động-unit-tests)
8. [Nhóm Thực Hiện](#8-nhóm-thực-hiện)

---

## 1. Tổng Quan Đề Tài & Mục Tiêu
* **Bài toán:** Phân loại văn bản đánh giá phim tiếng Anh thành hai nhãn cảm xúc: **Negative (`0`)** và **Positive (`1`)**.
* **Đóng góp kỹ thuật chính:**
  * Thiết lập quy trình kiểm toán dữ liệu (**Data Audit**) và phân chia dữ liệu phân tầng chống rò rỉ dữ liệu (**Data Leakage-Free**).
  * Xây dựng pipeline tiền xử lý dùng chung cho cả quá trình huấn luyện, đánh giá và suy luận thực tế (Demo).
  * Cài đặt các kiến trúc tuần tự trên PyTorch tối ưu độ dài chuỗi bằng kỹ thuật `pack_padded_sequence`, kết hợp `BCEWithLogitsLoss`, `Gradient Clipping` và `Early Stopping`.
  * Tự động hóa trực quan hóa quá trình huấn luyện qua **TensorBoard** và xuất báo cáo tổng hợp HTML/PDF.

---

## 2. Cấu Trúc Thư Mục Dự Án

```text
sentiment_analysis_lstm/
├── configs/                  # Các tệp cấu hình YAML cho từng mô hình (lstm, gru, bilstm, glove)
├── data/                     # Thư mục lưu trữ dữ liệu (không commit dữ liệu lớn lên Git)
│   ├── raw/                  # Dữ liệu gốc tải từ nguồn Stanford IMDb
│   ├── interim/              # Dữ liệu trung gian trong quá trình kiểm toán & làm sạch
│   └── processed/            # Dữ liệu đã mã hóa token, từ điển (vocab) sẵn sàng cho mô hình
├── demo/                     # Ứng dụng Web Demo suy luận trực tiếp (Python HTTP Server)
├── models/                   # Lưu trữ trọng số mô hình tốt nhất (best.pt) và metadata
├── reports/                  # Kết quả đánh giá, biểu đồ EDA, Confusion Matrix & Báo cáo cuối kỳ
│   ├── data_audit/           # Báo cáo kiểm tra chất lượng dữ liệu
│   └── final_report/         # Báo cáo tổng kết HTML/PDF
├── src/                      # Mã nguồn chính của hệ thống
│   ├── data/                 # Tải dữ liệu, Data Audit, Tokenizer, Vocabulary & DataLoader
│   ├── models/               # Định nghĩa Baseline (TF-IDF) và các mạng RNN (LSTM, GRU, BiLSTM)
│   ├── reporting/            # Sinh biểu đồ và tổng hợp báo cáo tự động
│   ├── training/             # Vòng lặp huấn luyện (Trainer), Loss, Checkpoint & Early Stopping
│   ├── utils/                # Các hàm tiện ích (Seed, Device CUDA/CPU, Logging)
│   ├── config.py             # Trình đọc và quản lý cấu hình thực nghiệm
│   ├── train.py              # Script huấn luyện mô hình
│   ├── evaluate.py           # Script đánh giá mô hình trên tập Test & phân tích lỗi
│   └── predict.py            # Dịch vụ suy luận (PredictService) cho ứng dụng Demo
├── tests/                    # Bộ kiểm thử đơn vị (Pytest) cho pipeline dữ liệu, mô hình & báo cáo
├── .env.example              # Biến môi trường mẫu
├── .gitignore                # Danh sách tệp/thư mục loại trừ khỏi Git
├── pytest.ini                # Cấu hình chạy kiểm thử tự động
├── requirements.txt          # Danh sách thư viện Python phụ thuộc
└── README.md                 # Tài liệu hướng dẫn tổng quan dự án
```

---

## 3. Cài Đặt Môi Trường

Yêu cầu **Python 3.10+** (khuyến nghị chạy trên môi trường ảo `venv` hoặc `conda`, hỗ trợ cả CPU và NVIDIA CUDA GPU).

```bash
# 1. Tạo môi trường ảo
python -m venv .venv

# 2. Kích hoạt môi trường ảo
# Trên Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Trên Linux/macOS:
source .venv/bin/activate

# 3. Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

---

## 4. Quy Trình Dữ Liệu & Kiểm Toán (Data Audit)

* **Nguồn dữ liệu:** [IMDb Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) gồm **50,000** bài đánh giá có nhãn (25,000 Train / 25,000 Test, cân bằng 50% Positive – 50% Negative).
* **Phân chia chống rò rỉ:** Từ 25,000 mẫu Train gốc, tách phân tầng theo `seed=42` thành **20,000 Train** và **5,000 Validation**. Bộ từ điển (`Vocabulary`, `min_freq=2`, `max_size=20,000`) và `TF-IDF Vectorizer` chỉ được `fit` duy nhất trên tập 20,000 Train.
* **Tiền xử lý văn bản:** Giải mã HTML entities, chuẩn hóa Unicode NFKC, xóa thẻ HTML (`<br />`), giữ lại các từ viết tắt phủ định (`don't`, `not`) và đệm/cắt chuỗi cố định độ dài.

> ⚠️ **Lưu ý Git:** Không commit các thư mục dữ liệu lớn (`data/raw/`, `data/processed/`) hoặc trọng số nặng (`*.pt`) lên GitHub.

---

## 5. Hướng Dẫn Chạy & Tái Lập Thực Nghiệm

### Bước 1: Tải dữ liệu và kiểm toán chất lượng (Data Audit)
```bash
python -m src.data.download --dest data/raw
```

### Bước 2: Huấn luyện và đánh giá mô hình Baseline (TF-IDF + Logistic Regression)
```bash
python -m src.evaluate --model baseline --raw-dir data/raw/aclImdb --models-dir models_full --reports-dir reports_full
```

### Bước 3: Huấn luyện các mô hình Deep Learning (LSTM / GRU / BiLSTM / GloVe)
```bash
# Huấn luyện LSTM trên dữ liệu đầy đủ (thêm --device cuda nếu dùng GPU)
python -m src.train --config configs/lstm_full_data.yaml --raw-dir data/raw/aclImdb --models-dir models_full_data

# Đánh giá trên tập Test độc lập (25,000 reviews)
python -m src.evaluate --model lstm --raw-dir data/raw/aclImdb --models-dir models_full_data --reports-dir reports_full_data

# Huấn luyện mô hình BiLSTM + Pre-trained GloVe
python -m src.train --config configs/glove.yaml
python -m src.evaluate --model glove
```

### Bước 4: Theo dõi huấn luyện trên TensorBoard & Chạy Web Demo
```bash
# Mở TensorBoard theo dõi Loss / Accuracy
tensorboard --logdir=runs --port=6006

# Khởi chạy ứng dụng Demo suy luận cảm xúc
python -m demo.app
```

---

## 6. Tổng Hợp Kết Quả Thực Nghiệm

Kết quả đánh giá trên tập **Test độc lập (25,000 reviews)**:

| Mô hình | Đặc trưng / Embedding | Test Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** | Unigram + Bigram (50k features) | **89.92%** | 0.8965 | 0.9026 | **0.8995** |
| **BiLSTM + GloVe** | Pre-trained GloVe.6B (100d) | **88.65%** | 0.8842 | 0.8894 | **0.8868** |
| **BiLSTM** | Train from scratch | 83.40% | 0.8315 | 0.8378 | 0.8346 |
| **GRU** | Train from scratch | 72.30% | 0.7195 | 0.7310 | 0.7252 |
| **LSTM** | Train from scratch | 70.86% | 0.7042 | 0.7189 | 0.7115 |

---

## 7. Kiểm Thử Tự Động (Unit Tests)

Hệ thống tích hợp bộ kiểm thử `pytest` trong thư mục `tests/` để đảm bảo tính toàn vẹn của pipeline dữ liệu, mô hình, đánh giá và xuất báo cáo:

```bash
pytest -v
```

---

## 8. Nhóm Thực Hiện

Đồ án học phần **Học Sâu (Deep Learning)** — Khoa Công nghệ Thông tin, Trường Đại học Giao thông Vận tải TP.HCM (**UTH**).

| STT | Họ và Tên | MSSV | Vai trò chính |
| :---: | :--- | :---: | :--- |
| 1 | **Võ Việt Đức** | `042206001838` | Tích hợp hệ thống, cấu hình, TensorBoard & điều phối repository |
| 2 | **Vũ Đình Quốc Anh** | `030206014706` | Thu thập, kiểm toán (Data Audit) và khám phá dữ liệu (EDA) |
| 3 | **Vũ Duy Căn** | `079206038855` | Tokenizer, Vocabulary, Padding & DataLoader |
| 4 | **Nguyễn Thành Phát** | `079206018058` | Kiến trúc mạng LSTM, Training Loop, Checkpoint & History |
| 5 | **Lê Minh Khang** | `074206001537` | Baseline TF-IDF, GRU, BiLSTM & cấu hình GloVe |
| 6 | **Đặng Tiến Đức** | `077206008565` | Metrics, Confusion Matrix, đánh giá Test & Error Analysis |
| 7 | **Trương Phạm Đình Phú** | `079206039381` | Ứng dụng Web Demo & xuất báo cáo tổng hợp HTML/PDF |