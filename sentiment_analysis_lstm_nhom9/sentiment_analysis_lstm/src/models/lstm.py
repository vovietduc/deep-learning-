"""Mô hình chính: Embedding + LSTM + Dense (Linear)."""

from .recurrent import RecurrentClassifier


class LSTMClassifier(RecurrentClassifier):
    """Embedding -> LSTM (1 chiều) -> Dropout -> Linear -> 1 logit."""

    def __init__(self, vocab_size: int, embedding_dim: int = 128, hidden_dim: int = 128,
                 num_layers: int = 1, dropout: float = 0.5, pad_idx: int = 0, **kwargs):
        kwargs.pop("rnn_type", None)
        kwargs.pop("bidirectional", None)
        super().__init__(vocab_size, embedding_dim, hidden_dim, num_layers, dropout,
                         rnn_type="lstm", bidirectional=False, pad_idx=pad_idx, **kwargs)
