# Evaluation

Người phụ trách: Đặng Đức. Code: `src/evaluation/{metrics,confusion_matrix,error_analysis,visualization,report}.py`, `src/evaluate.py`.
Test: `tests/test_evaluation.py` (đối chiếu với scikit-learn).

Đánh giá trên tập test 25.000 review độc lập (không dùng khi train, chọn epoch hay chọn hyperparameter).

```bash
python -m src.evaluate --model baseline
python -m src.evaluate --model lstm     # đọc models/lstm/best.pt
python -m src.evaluate --model gru
python -m src.evaluate --model bilstm
```

## Metric (lớp dương = positive)

|  | Dự đoán positive | Dự đoán negative |
|---|---|---|
| Thật positive | TP | FN |
| Thật negative | FP | TN |

- Accuracy = (TP+TN)/N; Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = 2PR/(P+R).
- Specificity = TN/(TN+FP); ROC-AUC tính từ xác suất dự đoán.
- Mẫu số bằng 0 thì metric = 0 (không chia cho 0).
- **Giới hạn của accuracy:** khi lớp mất cân bằng, đoán toàn lớp đa số vẫn có accuracy cao (95/5 -> 0.95) nhưng recall lớp thiểu số = 0
  (có test `test_accuracy_misleading_on_imbalance`). IMDb cân bằng 50/50 nên accuracy dùng được, nhưng vẫn báo cáo Precision/Recall/F1.

## Artifact (`reports/<model>/`)

`metrics.json` (metric, TP/FP/TN/FN, ROC-AUC, meta, lỗi theo độ dài), `predictions.csv`, `confusion_matrix.csv/.png`,
`error_analysis.json` (FP/FN tự tin nhất sai).

## Error analysis

Đọc `error_analysis.json`: các review bị đoán sai với độ tự tin cao nhất, và bảng tỉ lệ lỗi theo độ dài review
(giả thuyết cần kiểm chứng: review dài hơn `max_length` bị cắt mất kết luận nên khó hơn). Nhận xét cụ thể
chỉ viết sau khi có kết quả thật.

Chưa có số liệu trong tài liệu này: số liệu thật nằm trong `reports/` sau khi chạy và trong `reports/final_report/`.
