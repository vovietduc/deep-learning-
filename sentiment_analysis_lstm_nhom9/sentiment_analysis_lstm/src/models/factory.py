"""Tạo model từ cấu hình / từ checkpoint (dùng chung cho train, evaluate, demo)."""

from typing import Any, Dict, Optional

import torch

from ..config import Config
from ..data.vocabulary import Vocabulary
from .bilstm import BiLSTMClassifier
from .glove import GloVeLSTMClassifier, load_glove_matrix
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
    if m.type == "glove":
        if not m.glove_path:
            raise ValueError("model.glove_path is required for model.type='glove'")
        matrix, stats = load_glove_matrix(cfg.path(m.glove_path), vocab, m.embedding_dim, cfg.seed)
        print(f"[glove] coverage {stats['found']}/{stats['vocab_words']} = {stats['coverage']:.1%}")
        model = GloVeLSTMClassifier(len(vocab), matrix, freeze_embeddings=m.freeze_embeddings, **common)
        model.config["glove_coverage"] = stats
        return model
    raise ValueError(f"Unknown model type: {m.type}")


def model_from_checkpoint_config(model_config: Dict[str, Any]) -> RecurrentClassifier:
    """Dựng lại đúng kiến trúc từ RecurrentClassifier.config (không cần tải lại GloVe)."""
    mc = {k: v for k, v in model_config.items() if k != "glove_coverage"}
    return RecurrentClassifier(**mc)
