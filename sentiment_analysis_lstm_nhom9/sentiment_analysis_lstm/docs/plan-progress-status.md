# Plan & Progress Status

> Bảng tiến độ theo phân công chi tiết tại [team-assignment.md](team-assignment.md).
> Mốc tổng duyệt theo kế hoạch nhóm: **Thứ Năm, 26/11/2026**.
> Cấu trúc và các đường dẫn code là kế hoạch triển khai; chỉ đánh dấu hoàn thành khi code đã chạy và có bằng chứng test.

## 1. Theo dõi 7 thành viên

Trạng thái được ghi theo bằng chứng thực tế tại thời điểm bàn giao code (28/11/2026):
- **Code + test (CPU, không cần PyTorch)**: đã viết và `pytest` pass (75 test).
- **Code viết xong, test cần PyTorch**: 17 test (model, training, checkpoint, evaluate, demo, baseline) đã được viết
  nhưng CHƯA chạy được vì môi trường soạn thảo không có PyTorch và không tải được dữ liệu. Nhóm cần chạy `python -m pytest -q`
  trên máy có PyTorch và sửa nếu có lỗi.
- **Chưa chạy trên IMDb thật**: chưa có kết quả thực nghiệm nào (download, audit thật, train, evaluate, demo).

| Thành viên | Module / phạm vi | Trạng thái | Bằng chứng / việc còn lại |
|---|---|---|---|
| Võ Việt Đức | `src/config.py`, `utils/{seed,device,tensorboard}.py`, `scripts/run_project.py`, README, docs | Code + test config/seed pass; device test cần torch | Chạy `run_project.py smoke` trên máy có torch; kiểm tra TensorBoard thật |
| Quốc Anh | `download`, `inspect`, `audit`, `eda`, `sample_data`, `run_data_audit.py`, `notebooks/eda.ipynb` | Code + test pass (dữ liệu giả) | Cần: tải IMDb thật, chạy audit/EDA, chốt `max_length` từ EDA |
| Duy Căn | tokenizer, vocabulary, padding, dataset, `test_preprocessing.py`, notebook | Bàn giao từ `preprocessing_deliverable (1)`; test tokenizer/vocab/padding pass, test dataset cần torch | Chạy test dataset với torch |
| Thành Phát | `models/recurrent.py`, `lstm.py`, `training/*`, `train.py` | Code viết xong, CHƯA chạy (cần torch) | Model/training smoke, normal training, ghi hyperparameter thực tế |
| Minh Khang | `baseline.py`, `gru.py`, `bilstm.py`, `glove.py`, `factory.py`, `configs/` | Baseline đã chạy thử trên dữ liệu giả (sklearn); GRU/BiLSTM/GloVe chưa chạy | Train GRU/BiLSTM; tải GloVe nếu làm GloVe |
| Đặng Đức | `evaluation/*`, `evaluate.py` | Code + test metric pass (đối chiếu sklearn) | Đánh giá model thật trên test 25.000; viết nhận xét error analysis |
| Đình Phú | `demo/*`, `reporting/*`, `generate_reports.py`, `predict.py` | Báo cáo HTML/PDF chạy thử với artifact giả; HTTP demo test pass với service giả; PredictService cần torch | Chạy demo với `best.pt` thật; sinh báo cáo cuối từ kết quả thật |

## 2. Tiêu chí hoàn thành module

Mỗi thành viên phải bàn giao đủ:
1. Source code trong đúng thư mục đã thống nhất.
2. Smoke test hoặc unit test phù hợp.
3. Lệnh chạy và kết quả thực tế.
4. Tài liệu giải thích input, output và luồng xử lý.
5. Phần trình bày vấn đáp 3–5 phút và demo module.

## 3. Quy tắc phối hợp

- Quốc Anh phụ trách download/inspect/audit/EDA; Duy Căn phụ trách tokenizer/vocabulary/padding/dataset adapter. Hai người thống nhất schema dữ liệu.
- Thành Phát phụ trách LSTM/training; Võ Việt Đức phối hợp config và TensorBoard integration.
- Minh Khang dùng chung split và preprocessing; Đặng Đức đánh giá các model bằng cùng test set và metric.
- Đình Phú nhận artifact dữ liệu từ Quốc Anh và metrics/plots từ Đặng Đức để sinh báo cáo; không tự hard-code kết quả.
- Võ Việt Đức review Pull Request và tích hợp vào main.
- Mỗi người làm trên feature branch, không push trực tiếp main.
- Chỉ dùng TensorBoard; không triển khai ThingSpeak.
- Không commit dataset gốc, checkpoint lớn, event logs và secrets.

## 4. Mốc tổng duyệt

| Mốc | Kết quả cần có |
|---|---|
| Trước 22/11 | Data audit/EDA và preprocessing smoke; model/training smoke |
| Trước 23/11 | Normal data run; LSTM baseline train được |
| Trước 24/11 | TensorBoard, checkpoint, history; baseline và evaluation bước đầu |
| Trước 25/11 | Extension trong phạm vi khả thi; demo và HTML/PDF report |
| **26/11/2026** | Tổng duyệt: clone/run, trình bày module và trả lời vấn đáp |

## 5. Cập nhật tiến độ

Thành viên cập nhật trạng thái, PR và bằng chứng chạy thực tế sau mỗi lần bàn giao. Không dùng trạng thái “Hoàn thành” khi chưa chạy kiểm thử.
