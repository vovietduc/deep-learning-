# Demo

Người phụ trách: Đình Phú. Code: `src/demo/predict_service.py`, `src/demo/app.py`, `src/predict.py`.

## Chạy

```bash
python -m src.demo.app --checkpoint models/lstm/best.pt --port 8000     # web: http://127.0.0.1:8000
python -m src.predict --model lstm --text "A wonderful, moving film!"   # dòng lệnh
```
Cần `models/lstm/best.pt` (train trước: `python -m src.train --config configs/lstm.yaml`).
Web app chỉ dùng thư viện chuẩn của Python (không cần Gradio/Streamlit). API: `POST /predict` với `{"text": "..."}`.

## Luồng

review -> `Tokenizer` (cấu hình lưu trong checkpoint) -> `encode_text` (vocabulary + pad/truncate như lúc train)
-> model (`input_ids`, `length`) -> sigmoid -> Positive/Negative + độ tin cậy.
Tokenizer, vocabulary, `max_length` được đọc từ checkpoint nên demo xử lý GIỐNG HỆT lúc train.

## Tình huống

| Input | Kết quả |
|---|---|
| review bình thường | `Positive`/`Negative` + `probability_positive`, `confidence` |
| rỗng / chỉ khoảng trắng / chỉ thẻ HTML | `status: error` kèm thông báo, không gọi model |
| toàn từ ngoài vocabulary | trả kết quả kèm `warning` (không đáng tin) |
| quá dài | cắt 20.000 ký tự đầu, sau đó cắt theo `max_length` |

Mô hình chỉ huấn luyện trên review phim tiếng Anh.
