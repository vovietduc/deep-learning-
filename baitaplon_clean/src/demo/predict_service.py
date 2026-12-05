"""Dịch vụ dự đoán: review thô -> tiền xử lý -> model -> Positive/Negative.

Dùng ĐÚNG tokenizer, vocabulary, max_length, padding đã lưu trong checkpoint (cùng lúc train),
và hàm encode_text() dùng chung với Dataset để không lệch tiền xử lý giữa train và demo.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

MAX_CHARS = 20000


class PredictService:
    def __init__(self, model, tokenizer, vocab, max_length: int, padding: str = "post",
                 truncating: str = "post", device: str = "cpu", name: str = "model"):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer, self.vocab = tokenizer, vocab
        self.max_length, self.padding, self.truncating = max_length, padding, truncating
        self.name = name

    @classmethod
    def from_checkpoint(cls, path: Union[str, Path], device: str = "cpu") -> "PredictService":
        from ..config import ROOT
        from ..training.checkpoint import load_checkpoint

        p = Path(path)
        p = p if p.is_absolute() else ROOT / p
        ckpt = load_checkpoint(p, map_location="cpu")
        pre = ckpt["preprocessing"]
        return cls(ckpt["model"], ckpt["tokenizer"], ckpt["vocab"], pre["max_length"],
                   pre["padding"], pre["truncating"], device, name=ckpt["config"].get("name", p.parent.name))

    def predict(self, text: Optional[str]) -> Dict[str, Any]:
        """Trả về dict: status 'ok' | 'error'; khi ok có label, probability_positive, confidence."""
        from ..data.dataset import encode_text

        if text is None or not isinstance(text, str) or not text.strip():
            return {"status": "error", "message": "Vui lòng nhập nội dung review (không để trống)."}
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS]
        tokens = self.tokenizer.tokenize(text)
        if not tokens:
            return {"status": "error", "message": "Review không chứa từ nào hợp lệ sau khi làm sạch."}
        ids, length = encode_text(text, self.tokenizer, self.vocab, self.max_length,
                                  self.padding, self.truncating)
        t = self.torch
        with t.no_grad():
            logit = self.model(t.tensor([ids], dtype=t.long, device=self.device),
                               t.tensor([length], dtype=t.long))
            prob = float(t.sigmoid(logit)[0])
        known = sum(1 for i in self.vocab.encode(tokens) if i != self.vocab.UNK_ID)
        positive = prob >= 0.5
        result = {"status": "ok", "label": "Positive" if positive else "Negative",
                  "probability_positive": round(prob, 4),
                  "confidence": round(prob if positive else 1 - prob, 4),
                  "n_tokens": len(tokens), "n_known_tokens": known, "model": self.name}
        if known == 0:
            result["warning"] = "Không từ nào có trong vocabulary; kết quả không đáng tin cậy."
        return result
