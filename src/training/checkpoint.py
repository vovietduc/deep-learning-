"""Lưu/nạp checkpoint tự chứa: trọng số + cấu hình model + vocabulary + cấu hình tiền xử lý.

Nhờ vậy evaluate và demo dựng lại ĐÚNG tokenizer/vocabulary/max_length đã dùng khi train.
Checkpoint (*.pt) không commit lên Git.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch

from ..data.tokenizer import Tokenizer
from ..data.vocabulary import Vocabulary
from ..models.factory import model_from_checkpoint_config


def vocabulary_from_tokens(tokens: List[str], min_freq: int = 1, max_size: Optional[int] = None) -> Vocabulary:
    vocab = Vocabulary(min_freq=min_freq, max_size=max_size)
    vocab.token_to_id = {t: i for i, t in enumerate(tokens)}
    vocab.id_to_token = {i: t for i, t in enumerate(tokens)}
    return vocab


def save_checkpoint(path: Union[str, Path], model, vocab: Vocabulary, tokenizer: Tokenizer,
                    preprocessing: Dict[str, Any], config: Dict[str, Any], epoch: int,
                    best_val_acc: float, best_val_loss: float, history: List[Dict[str, float]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "model_config": model.config,
        "vocab_tokens": [vocab.id_to_token[i] for i in range(len(vocab))],
        "vocab_min_freq": vocab.min_freq,
        "vocab_max_size": vocab.max_size,
        "tokenizer_config": tokenizer.get_config(),
        "preprocessing": preprocessing,
        "config": config,
        "epoch": epoch,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "history": history,
    }, path)


def load_checkpoint(path: Union[str, Path], map_location: Any = "cpu") -> Dict[str, Any]:
    """Nạp checkpoint và dựng lại model, tokenizer, vocabulary."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}. Train the model first (python -m src.train).")
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    model = model_from_checkpoint_config(ckpt["model_config"])
    model.config = dict(ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tk = ckpt["tokenizer_config"]
    ckpt["tokenizer"] = Tokenizer(lowercase=tk["lowercase"], keep_punctuation=tk["keep_punctuation"])
    ckpt["vocab"] = vocabulary_from_tokens(ckpt["vocab_tokens"], ckpt["vocab_min_freq"], ckpt["vocab_max_size"])
    ckpt["model"] = model
    return ckpt
