"""Mở rộng: GRU (ít cổng hơn LSTM, không có cell state)."""

from .recurrent import RecurrentClassifier


class GRUClassifier(RecurrentClassifier):
    def __init__(self, vocab_size: int, embedding_dim: int = 128, hidden_dim: int = 128,
                 num_layers: int = 1, dropout: float = 0.5, pad_idx: int = 0, **kwargs):
        kwargs.pop("rnn_type", None)
        kwargs.pop("bidirectional", None)
        super().__init__(vocab_size, embedding_dim, hidden_dim, num_layers, dropout,
                         rnn_type="gru", bidirectional=False, pad_idx=pad_idx, **kwargs)
