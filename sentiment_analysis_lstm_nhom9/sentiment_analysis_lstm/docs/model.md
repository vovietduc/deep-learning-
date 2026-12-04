# Model

Bài toán: phân loại nhị phân cảm xúc review (negative=0, positive=1).
Model chính: Embedding -> LSTM -> Dense (Linear) -> 1 logit. Baseline: TF-IDF + Logistic Regression.
Mở rộng: GRU, Bidirectional LSTM, GloVe. Cả bốn model neural dùng cùng split, tokenizer, vocabulary,
`max_length` và hyperparameter huấn luyện (xem `configs/`), chỉ khác kiến trúc.

# Embedding

## 1. Vai trò

Sau tiền xử lý, mỗi review là một chuỗi token ID, ví dụ `[12, 45, 78, 9, 31, 0, 0, …]`.
ID chỉ là chỉ số, không mang ý nghĩa ngữ nghĩa (ID 45 không “gần” ID 46). `nn.Embedding` là bảng tra
`(vocab_size, embedding_dim)`: mỗi ID được thay bằng một vector thực có số chiều cố định, và các vector này
được học trong lúc training để phù hợp với bài toán phân loại cảm xúc.

```text
Token ID → Embedding Layer → vector → LSTM
```

## 2. Tensor shape

| Bước | Shape |
|---|---|
| `input_ids` (đầu ra DataLoader) | `(batch_size, max_length)` — `torch.long` |
| Sau Embedding | `(batch_size, max_length, embedding_dim)` — `torch.float` |
| `lengths` (tuỳ chọn) | `(batch_size,)` — `torch.long` |

Ví dụ `batch_size=32`, `max_length=200`, `embedding_dim=128`: `(32, 200)` → `(32, 200, 128)`.

## 3. Quy ước giữa preprocessing và model

Các điểm sau cần thống nhất với Thành Phát (`src/models/lstm.py`) trước khi viết model:

1. `vocab_size = len(vocabulary)` (đã gồm `<PAD>` và `<UNK>`).
2. `nn.Embedding(vocab_size, embedding_dim, padding_idx=0)`: vector của `<PAD>` luôn bằng 0 và không được cập nhật gradient.
3. Dataset dùng **padding ở cuối** (`post`). Nếu model lấy hidden state cuối cùng (`h_n`) của LSTM mà không
   xử lý padding, LSTM sẽ đọc hàng loạt `<PAD>` sau phần review thật và trạng thái cuối bị “loãng”.
   Có hai cách xử lý đúng:
   - Dùng `lengths`: tạo dataset với `return_lengths=True`, rồi
     `pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)`
     trước khi đưa vào LSTM (khuyến nghị); hoặc
   - Dùng `padding="pre"` để review thật nằm sát cuối chuỗi.
4. Interface của dataset (xem `docs/data.md`, mục 8) cố định: không đổi thứ tự `(input_ids, [length,] label)`
   sau khi model bắt đầu dùng.
5. Nhãn là `torch.long`; nếu dùng `BCEWithLogitsLoss` thì ép `label.float()` trong training loop.

## 4. Embedding khởi tạo

Mặc định khởi tạo ngẫu nhiên và học trong training. Phần mở rộng GloVe (Minh Khang) khởi tạo ma trận
embedding từ vector pretrained theo vocabulary này (`<PAD>` = vector 0); cần ghi rõ freeze hay fine-tune.

## 5. Tham số

Số tham số của lớp Embedding = `vocab_size × embedding_dim`. Vocabulary lớn làm tăng đáng kể số tham số,
nên `min_freq` và `max_size` ảnh hưởng trực tiếp đến kích thước mô hình.


---

# LSTM (mô hình chính)

Người phụ trách: Thành Phát. Code: `src/models/recurrent.py` (lõi chung), `lstm.py`.

```text
input_ids (B, T) --Embedding(V, 128, padding_idx=0)--> (B, T, 128) --Dropout-->
  pack_padded_sequence(lengths) --LSTM(128 -> 128)--> h_n (1, B, 128) --h_n[-1]--> Dropout --Linear(128 -> 1)--> logit (B,)
```

- **Embedding:** bảng tra (V x 128); `<PAD>` (ID 0) có vector 0 và không được cập nhật.
- **LSTM:** ở mỗi bước, các cổng (forget, input, output) quyết định xoá bớt, ghi thêm và xuất ra từ cell state `c_t`;
  `h_t = o_t * tanh(c_t)`. Cell state giúp gradient truyền qua chuỗi dài tốt hơn RNN thường.
- **pack_padded_sequence:** vì padding ở cuối (`post`), nếu không dùng `lengths` thì LSTM đọc cả các `<PAD>`
  trước khi lấy hidden state cuối. Packing đảm bảo `h_n` là của token thật cuối cùng
  (test `test_padding_does_not_change_output`).
- **Đầu ra:** một logit; xác suất positive = sigmoid(logit); dự đoán positive khi >= 0.5.
- **Loss:** `BCEWithLogitsLoss` (sigmoid + cross-entropy nhị phân, ổn định số học).

# Baseline

Người phụ trách: Minh Khang. `src/models/baseline.py`: TF-IDF (unigram + bigram, tối đa 50.000 đặc trưng,
`sublinear_tf`) + Logistic Regression. TF-IDF fit CHỈ trên train; dùng cùng tokenizer, split và seed.
Chạy: `python -m src.models.baseline`.

# Các mở rộng

| Model | File | Khác biệt so với LSTM | Config |
|---|---|---|---|
| GRU | `gru.py` | 2 cổng (reset, update), không có cell state; ít tham số hơn | `configs/gru.yaml` |
| BiLSTM | `bilstm.py` | đọc xuôi + ngược, ghép hai hidden state cuối (Linear nhận 2x hidden) | `configs/bilstm.yaml` |
| GloVe | `glove.py` | khởi tạo Embedding từ GloVe 6B 100d; từ không có trong GloVe khởi tạo ngẫu nhiên nhỏ | `configs/glove.yaml` |

GloVe cần tải thủ công `glove.6B.zip` (https://nlp.stanford.edu/projects/glove/) và đặt
`glove.6B.100d.txt` vào `data/raw/glove/`. Độ phủ (số từ vocabulary có trong GloVe) được in khi train.
Đây là embedding_dim=100 (khác 128 của các model còn lại) nên khi so sánh cần nêu rõ điều này.

**So sánh công bằng:** cùng 20.000 train / 5.000 validation (seed 42), cùng vocabulary, cùng test 25.000, cùng
optimizer/lr/batch size/epoch tối đa/early stopping. Chọn epoch tốt nhất bằng validation, KHÔNG dùng test.

Số tham số và kết quả thực tế được ghi tự động trong `reports/<model>/metrics.json` (`meta.n_parameters`).
