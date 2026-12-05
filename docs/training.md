# Training

Người phụ trách: Thành Phát (model/training), Võ Việt Đức (config/seed/device/TensorBoard).
Code: `src/train.py`, `src/training/{trainer,loss,checkpoint}.py`, `src/config.py`, `src/utils/`.

## Quy trình

1. Đọc `configs/<model>.yaml` (kiểm tra hợp lệ, từ chối khoá lạ).
2. `set_seed` -> tách train/validation phân tầng -> vocabulary CHỈ từ train -> Dataset/DataLoader (`return_lengths=True`).
3. Model -> Adam -> `Trainer.fit`: mỗi epoch chạy train rồi validation, ghi history + TensorBoard.
4. Lưu `models/<name>/best.pt` khi validation loss cải thiện; dừng sớm sau `early_stopping_patience` epoch không cải thiện.

## Hyperparameter mặc định (`configs/default.yaml`)

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| max_length | 384 | cắt/đệm review; kiểm tra tỉ lệ bị cắt bằng EDA |
| vocab | min_freq=2, tối đa 20.000 | chỉ từ train |
| embedding_dim / hidden_dim | 128 / 128 | 1 lớp RNN |
| dropout | 0.5 | trên embedding và trước Linear |
| optimizer | Adam, lr=1e-3 | `weight_decay=0` |
| batch_size / epochs | 64 / tối đa 10 | |
| grad_clip | 1.0 | chống bùng nổ gradient |
| early stopping | patience=3 theo validation loss | |
| seed | 42 | |

Đây là giá trị khởi đầu hợp lý, chưa được tinh chỉnh; nếu nhóm đổi, sửa trong YAML và ghi lại trong báo cáo.

## Lệnh

```bash
python -m src.train --config configs/lstm.yaml          # train đầy đủ
python -m src.train --config configs/gru.yaml
python -m src.train --config configs/bilstm.yaml
python -m src.train --config configs/glove.yaml         # cần file GloVe
python scripts/run_project.py smoke                     # smoke run trên dữ liệu giả (1-2 epoch)
python -m src.train --config configs/smoke.yaml --raw-dir data/raw/aclImdb --limit-per-class 200   # smoke trên IMDb thật
```

## TensorBoard

`Trainer` ghi mỗi epoch: `loss/train`, `loss/val`, `accuracy/train`, `accuracy/val`, `learning_rate` vào
`runs/<name>/`. Xem: `python -m tensorboard.main --logdir runs` (hoặc `python scripts/run_project.py tensorboard`)
rồi mở http://localhost:6006. Nếu chưa cài tensorboard, training vẫn chạy (writer rỗng + cảnh báo).
Event logs không commit lên Git.

## Artifact

`models/<name>/{best.pt, vocab.json, preprocessing_config.json}`; `reports/<name>/{history.json, training_curves.png, split_manifest.json}`.
`best.pt` chứa trọng số, cấu hình model, vocabulary và cấu hình tiền xử lý nên evaluate/demo dựng lại đúng như lúc train.

## Lỗi thường gặp

- `FileNotFoundError: Dataset directory not found`: chưa tải dữ liệu (`python -m src.data.download`).
- `CUDA is not available`: đặt `train.device: cpu` hoặc `auto`.
- GloVe `FileNotFoundError`: chưa tải file GloVe.
- Loss không giảm: kiểm tra lr, `grad_clip`, và chạy smoke test để loại trừ lỗi dữ liệu.


### Mixed precision (AMP)

Các cấu hình đầy đủ bật `train.amp: true`. AMP chỉ được kích hoạt khi thiết bị là CUDA; khi chạy CPU, trainer tự tắt AMP và ghi thông báo. Kiểm tra `amp_requested` và `amp_enabled` trong `reports/<model>/history.json` để xác nhận trạng thái thực tế.

### GloVe

```powershell
python -m src.data.download_glove --dest data/raw/glove
python -m src.train --config configs/glove.yaml
```
