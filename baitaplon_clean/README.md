# Phân tích Cảm xúc Review Phim IMDb — So sánh Kiến trúc Mạng Hồi quy (LSTM vs. GRU) & Thuật toán Tối ưu (Optimizer)

Dự án xây dựng quy trình học sâu (Deep Learning) hoàn chỉnh cho bài toán phân loại cảm xúc nhị phân (**Positive / Negative**) trên bộ dữ liệu chuẩn **IMDb Movie Reviews (50.000 mẫu)** bằng PyTorch. Nghiên cứu tập trung đánh giá tác động của hai kiến trúc mạng hồi quy (**LSTM** và **GRU**) khi huấn luyện tầng Embedding từ đầu kết hợp với ba thuật toán tối ưu hóa kinh điển (**SGD + Momentum**, **RMSprop**, **Adam**).

---

## 1. Kết quả Thực nghiệm Chính (Tập kiểm thử 25.000 mẫu)

Tất cả các mô hình đều được huấn luyện trên cùng bộ dữ liệu phân tầng (`20.000 Train / 5.000 Val / 25.000 Test`), độ dài chuỗi tối đa `384 token`, kích thước từ vựng `20.000`, hàm mất mát `BCEWithLogitsLoss`, và cơ chế dừng sớm `Early Stopping (patience = 3)` trên GPU NVIDIA GeForce RTX 3050.

| Mô hình & Optimizer | Learning Rate | Best Epoch | Test Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gru_rmsprop` (Tốt nhất)** | `0.001` | Epoch 5 | **82.48%** | **80.45%** | **85.83%** | **0.8305** |
| **`lstm_rmsprop`** | `0.001` | Epoch 7 | **80.84%** | 78.39% | 85.15% | **0.8163** |
| **`gru_adam`** | `0.001` | Epoch 2 | 72.30% | 68.54% | 82.44% | 0.7485 |
| **`lstm_adam`** | `0.001` | Epoch 2 | 70.86% | 71.96% | 68.35% | 0.7011 |
| **`gru_sgd` (Momentum 0.9)** | `0.050` | Epoch 3 | 67.72% | 64.75% | 77.82% | 0.7068 |
| **`lstm_sgd` (Momentum 0.9)** | `0.050` | Epoch 3 | 63.96% | 63.90% | 64.20% | 0.6405 |

### Nhận xét rút ra từ thực nghiệm:
* **So sánh kiến trúc (GRU vs. LSTM):** Trên cả ba bộ tối ưu, **GRU** đều đạt độ chính xác và F1-Score cao hơn **LSTM** từ **1.44% đến 3.76%**. Do cấu trúc 2 cổng gọn nhẹ hơn (2,659,201 tham số so với 2,692,225 tham số của LSTM), GRU giảm thiểu hiện tượng quá khớp (overfitting) hiệu quả hơn khi huấn luyện từ đầu trên 20.000 văn bản.
* **So sánh thuật toán tối ưu (RMSprop vs. Adam vs. SGD):** **RMSprop** vượt trội hoàn toàn (đạt >80.8% ở cả hai kiến trúc) nhờ cơ chế điều chỉnh tốc độ học thích nghi ổn định trên dữ liệu chuỗi dài và đặc trưng từ vựng thưa. **Adam** hội tụ rất nhanh ở 2 epoch đầu nhưng sớm rơi vào trạng thái quá khớp trên tập huấn luyện, trong khi **SGD + Momentum** hội tụ chậm và đạt hiệu năng thấp nhất.

---

## 2. Cấu trúc Thư mục Dự án

```text
baitaplon--main/
├── configs/                  # File cấu hình YAML cho từng tổ hợp (lstm_adam, gru_rmsprop, ...)
├── data/
│   └── raw/aclImdb/          # Dữ liệu gốc IMDb (25.000 train, 25.000 test)
├── models/                   # Trọng số mô hình tốt nhất (*.pt) kèm từ điển & cấu hình tiền xử lý
├── reports/
│   ├── data_audit/           # Báo cáo kiểm toán dữ liệu và biểu đồ phân tích khám phá (EDA)
│   ├── final_report/         # Báo cáo tổng hợp tự động (final_report.html & final_report.pdf)
│   └── <model_name>/         # Chi tiết metrics.json, confusion_matrix.png, training_curves.png
├── runs/                     # Dữ liệu log phục vụ trực quan hóa trên TensorBoard
├── scripts/
│   ├── run_data_audit.py     # Kiểm tra tính toàn vẹn dữ liệu và vẽ biểu đồ phân phối
│   ├── run_optimizer_comparison.py  # Tự động huấn luyện & đánh giá 6 tổ hợp mô hình
│   ├── sync_tensorboard.py   # Xuất lịch sử huấn luyện sang TensorBoard
│   └── generate_reports.py   # Tổng hợp báo cáo HTML và PDF
└── src/
    ├── data/                 # Tokenizer, Vocabulary, Dataset, Padding
    ├── models/               # Kiến trúc LSTM, GRU, BiLSTM và Baseline TF-IDF
    ├── training/             # Vòng lặp huấn luyện, Early Stopping, Checkpoint
    ├── evaluation/           # Tính chỉ số Precision/Recall/F1, Ma trận nhầm lẫn, Phân tích lỗi
    ├── reporting/            # Trình tạo báo cáo HTML/PDF
    └── demo/                 # Ứng dụng Web Demo dự đoán cảm xúc trực tiếp