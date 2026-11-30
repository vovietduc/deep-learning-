# Giai đoạn 1 – Source audit & chuẩn hóa cấu hình

Cập nhật: 01/12/2026

## 1. Cấu hình đã chốt

- Python mục tiêu: 3.14 (Windows).
- GPU: NVIDIA RTX 3050 Laptop 6GB, CUDA runtime mục tiêu 12.8.
- max sequence length: 384 cho các cấu hình thực nghiệm đầy đủ.
- AMP: bật để kiểm thử; chỉ kích hoạt khi CUDA khả dụng. Khi chạy CPU phải tự fallback về FP32.
- GloVe: tải pretrained Stanford GloVe 6B 100d vào `data/raw/glove/`.
- Theo dõi training: TensorBoard בלבד; không dùng ThingSpeak.

## 2. Kiểm tra source ZIP đầy đủ

Nguồn đối chiếu: `sentiment_analysis_lstm_do_an_hoan_chinh.zip`.

- 114 entries, gồm 61 file Python.
- Unit tests trước chỉnh sửa: 107 passed trên Python 3.13.5 / CPU.
- Sau khi chỉnh sửa cục bộ: 106 passed trên Python 3.13.5 / CPU.
- Compileall: PASS.
- Smoke pipeline dữ liệu giả: PASS.
- Smoke train/evaluate dữ liệu giả: PASS; AMP được tự tắt khi thiết bị CPU.

Các smoke results không phải kết quả thực nghiệm IMDb và không được đưa vào báo cáo kết quả chính.

## 3. Vấn đề được phát hiện và xử lý trong bản làm việc cục bộ

1. Các YAML đầy đủ còn đặt max_length=256; thống nhất thành 384. Smoke config giữ 128 có chủ đích.
2. Trainer ban đầu không có AMP. Bản làm việc cục bộ bổ sung autocast + GradScaler, unscale trước gradient clipping và fallback CPU.
3. Trainer ban đầu còn gọi ThingSpeak. Bản làm việc cục bộ loại bỏ dependency và test ThingSpeak; TensorBoard giữ lại.
4. GloVe chỉ yêu cầu tải thủ công. Bản làm việc cục bộ thêm `src/data/download_glove.py` để tải archive chính thức và chỉ trích xuất `glove.6B.100d.txt`.
5. Requirements ban đầu không ghi rõ PyTorch phải được cài theo wheel phù hợp nền tảng. Bản làm việc cục bộ tách PyTorch khỏi requirements chung để tránh pip vô tình thay wheel CUDA.
6. Data audit script default được chỉnh sang max_length=384.
7. Thêm kiểm thử AMP CPU fallback.

## 4. Trạng thái GitHub

Branch: `feature/duc-integration-clean`.

Đã cập nhật trên GitHub:
- `configs/default.yaml`: max_sequence_length=384, runtime.amp=true.
- `src/config.py`: ProjectConfig defaults đồng bộ 384 và AMP bật.
- `README.md`: cập nhật mục tiêu Python 3.14, RTX 3050/CUDA 12.8 và cấu hình mới.

Chưa đưa toàn bộ source ZIP lên branch. Branch hiện tại mới là integration foundation; nhiều module data/model/training/evaluation/reporting chưa tồn tại trên branch. Không tuyên bố branch đã chạy end-to-end.

## 5. Việc cần xác minh trên máy chính

1. Kiểm tra Python 3.14 và wheel PyTorch CUDA 12.8 thực tế:
   `python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"`
2. Chạy `python -m pytest -q`.
3. Chạy AMP smoke trên CUDA, xác nhận `amp_enabled=true`.
4. Benchmark batch size và max_length=384 trên VRAM 6GB.
5. Chỉ sau đó mới chạy full IMDb experiments.

## 6. Cảnh báo về báo cáo

Không sử dụng số liệu từ smoke dataset, dữ liệu giả, CPU smoke hoặc báo cáo HTML/PDF cũ trong ZIP làm kết quả cuối. Chỉ sinh final report từ metrics/predictions/checkpoints của các lần chạy IMDb thật có log thiết bị và config.
