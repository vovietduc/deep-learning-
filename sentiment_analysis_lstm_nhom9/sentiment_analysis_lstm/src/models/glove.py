"""Mở rộng: khởi tạo Embedding bằng GloVe (https://nlp.stanford.edu/projects/glove/).

Cần file glove.6B.100d.txt (tải thủ công, không commit): đặt tại data/raw/glove/.
Từ trong vocabulary không có trong GloVe được khởi tạo ngẫu nhiên nhỏ; <PAD> = vector 0.
"""

from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
import torch

from ..data.vocabulary import Vocabulary
from .recurrent import RecurrentClassifier


def load_glove_matrix(glove_path: Union[str, Path], vocab: Vocabulary, embedding_dim: int,
                      seed: int = 42) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Trả về (ma trận (len(vocab), dim), thống kê độ phủ)."""
    path = Path(glove_path)
    if not path.exists():
        raise FileNotFoundError(
            f"GloVe file not found: {path}. Download glove.6B.zip from "
            "https://nlp.stanford.edu/projects/glove/ and extract glove.6B.100d.txt there.")
    rng = np.random.RandomState(seed)
    matrix = rng.normal(0.0, 0.1, (len(vocab), embedding_dim)).astype(np.float32)
    matrix[vocab.PAD_ID] = 0.0
    found = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            word, _, rest = line.partition(" ")
            idx = vocab.token_to_id.get(word)
            if idx is None or idx < 2:
                continue
            vec = np.asarray(rest.split(), dtype=np.float32)
            if vec.shape[0] != embedding_dim:
                raise ValueError(f"GloVe dimension {vec.shape[0]} != embedding_dim {embedding_dim}")
            matrix[idx] = vec
            found += 1
    n_real = max(1, len(vocab) - 2)
    return torch.from_numpy(matrix), {"found": found, "vocab_words": n_real,
                                      "coverage": round(found / n_real, 4)}


class GloVeLSTMClassifier(RecurrentClassifier):
    def __init__(self, vocab_size: int, pretrained_embeddings: torch.Tensor,
                 hidden_dim: int = 128, num_layers: int = 1, dropout: float = 0.5,
                 freeze_embeddings: bool = False, pad_idx: int = 0, **kwargs):
        kwargs.pop("rnn_type", None)
        kwargs.pop("bidirectional", None)
        super().__init__(vocab_size, pretrained_embeddings.shape[1], hidden_dim, num_layers, dropout,
                         rnn_type="lstm", bidirectional=False, pad_idx=pad_idx,
                         pretrained_embeddings=pretrained_embeddings,
                         freeze_embeddings=freeze_embeddings, **kwargs)
