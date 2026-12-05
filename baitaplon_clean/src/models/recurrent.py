"""Lõi chung của các mô hình tuần tự: Embedding -> RNN (LSTM/GRU) -> Dropout -> Linear.

Đầu vào : input_ids (batch, seq_len) kiểu long, padding_idx = 0, và lengths (batch,) độ dài thật.
Đầu ra  : logits (batch,) - một logit cho lớp "positive" (dùng BCEWithLogitsLoss, sigmoid > 0.5).

Dùng pack_padded_sequence với lengths nên LSTM KHÔNG đọc các <PAD> ở cuối chuỗi và
hidden state cuối cùng là của token thật cuối cùng (xem docs/model.md).
"""

from typing import Any, Dict, Optional

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class RecurrentClassifier(nn.Module):
    RNN_TYPES = {"lstm": nn.LSTM, "gru": nn.GRU}

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.5,
        rnn_type: str = "lstm",
        bidirectional: bool = False,
        pad_idx: int = 0,
        pretrained_embeddings: Optional[torch.Tensor] = None,
        freeze_embeddings: bool = False,
    ):
        super().__init__()
        if rnn_type not in self.RNN_TYPES:
            raise ValueError(f"rnn_type must be one of {list(self.RNN_TYPES)}")
        if vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        self.config: Dict[str, Any] = dict(
            vocab_size=vocab_size, embedding_dim=embedding_dim, hidden_dim=hidden_dim,
            num_layers=num_layers, dropout=dropout, rnn_type=rnn_type,
            bidirectional=bidirectional, pad_idx=pad_idx, freeze_embeddings=freeze_embeddings,
        )
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        if pretrained_embeddings is not None:
            if tuple(pretrained_embeddings.shape) != (vocab_size, embedding_dim):
                raise ValueError(
                    f"pretrained_embeddings shape {tuple(pretrained_embeddings.shape)} != "
                    f"({vocab_size}, {embedding_dim})")
            self.embedding.weight.data.copy_(pretrained_embeddings)
            self.embedding.weight.data[pad_idx].zero_()
        self.embedding.weight.requires_grad = not freeze_embeddings

        self.embed_dropout = nn.Dropout(dropout)
        self.rnn = self.RNN_TYPES[rnn_type](
            embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * (2 if bidirectional else 1), 1)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embed_dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(
            embedded, lengths.detach().cpu().clamp(min=1), batch_first=True, enforce_sorted=False)
        _, hidden = self.rnn(packed)
        if isinstance(hidden, tuple):  # LSTM trả về (h_n, c_n); chỉ cần h_n
            hidden = hidden[0]
        # h_n: (num_layers * num_directions, batch, hidden). Lấy lớp trên cùng.
        if self.bidirectional:
            last = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            last = hidden[-1]
        return self.fc(self.dropout(last)).squeeze(1)

    def count_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)
