# Project Design

Người phụ trách: Võ Việt Đức.

## Pipeline

```text
download -> inspect -> audit/EDA -> split train/val -> tokenizer -> vocabulary (chỉ train) -> padding -> Dataset/DataLoader
   -> Baseline (TF-IDF+LR) | LSTM | GRU | BiLSTM | GloVe -> Evaluation (test 25.000) -> Reporting (HTML/PDF) + Demo
```

## Module

| Thư mục | Vai trò |
|---|---|
| `src/config.py`, `configs/` | cấu hình YAML dùng chung train/evaluate/demo, kiểm tra hợp lệ |
| `src/utils/` | seed, device, TensorBoard writer |
| `src/data/` | download, inspect, audit, eda, tokenizer, vocabulary, padding, dataset |
| `src/models/` | `recurrent.py` (lõi), lstm/gru/bilstm/glove, baseline, factory |
| `src/training/` | trainer, loss, checkpoint |
| `src/evaluation/` | metrics, confusion matrix, error analysis, visualization, report |
| `src/demo/` | predict_service, app |
| `src/reporting/` | data/model/final report từ artifact thật (HTML + PDF) |
| `scripts/` | `run_project.py`, `run_data_audit.py`, `generate_reports.py` |

## Quy ước dùng chung

- Seed 42 cho split, khởi tạo, xáo batch. Validation tách phân tầng từ train; test chỉ dùng ở bước cuối.
- Vocabulary/TF-IDF chỉ fit trên train. `encode_text` là nguồn tiền xử lý duy nhất cho train/evaluate/demo.
- Nhãn: neg=0, pos=1. Model xuất 1 logit; ngưỡng 0.5.
- Checkpoint tự chứa (trọng số + cấu hình + vocabulary + tiền xử lý).
- Báo cáo chỉ đọc artifact trong `reports/`, không hard-code số liệu.
- Chỉ TensorBoard (không ThingSpeak). Không commit dataset, checkpoint, event logs.

## Chạy toàn bộ

```bash
pip install -r requirements.txt
python scripts/run_project.py smoke                          # kiểm tra nhanh (dữ liệu giả)
python scripts/run_project.py all                            # data -> baseline -> lstm/gru/bilstm -> evaluate -> report
python scripts/run_project.py tensorboard
python -m pytest -q
```
