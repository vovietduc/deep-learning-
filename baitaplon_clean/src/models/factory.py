"""Tạo model từ cấu hình / từ checkpoint (dùng chung cho train, evaluate, demo)."""

from typing import Any, Dict

from ..config import Config
from ..data.vocabulary import Vocabulary
from .bilstm import BiLSTMClassifier
from .gru import GRUClassifier
from .lstm import LSTMClassifier
from .recurrent import RecurrentClassifier


def build_model(cfg: Config, vocab: Vocabulary) -> RecurrentClassifier:
    m = cfg.model
    common = dict(hidden_dim=m.hidden_dim, num_layers=m.num_layers, dropout=m.dropout,
                  pad_idx=vocab.PAD_ID)
    if m.type == "lstm":
        return LSTMClassifier(len(vocab), m.embedding_dim, **common)
    if m.type == "gru":
        return GRUClassifier(len(vocab), m.embedding_dim, **common)
    if m.type == "bilstm":
        return BiLSTMClassifier(len(vocab), m.embedding_dim, **common)
    raise ValueError(f"Unknown model type: {m.type}")


def model_from_config(model_config: Dict[str, Any]) -> RecurrentClassifier:
    """Dựng lại đúng kiến trúc từ RecurrentClassifier.config."""
    return RecurrentClassifier(**model_config)


# Alias tương thích với src/training/checkpoint.py
model_from_checkpoint_config = model_from_config