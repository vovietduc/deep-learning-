"""Cấu hình chung cho train / evaluate / demo (đọc từ YAML, kiểm tra hợp lệ).

    cfg = load_config("configs/lstm.yaml")
    cfg = load_config("configs/lstm.yaml", overrides={"train.epochs": 1, "train.optimizer": "sgd"})
"""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODEL_TYPES = ("lstm", "gru", "bilstm")
OPTIMIZER_TYPES = ("adam", "sgd", "rmsprop")


@dataclass
class DataConfig:
    raw_dir: str = "data/raw/aclImdb"
    processed_dir: str = "data/processed"
    val_ratio: float = 0.2
    max_length: int = 384
    min_freq: int = 2
    max_vocab_size: Optional[int] = 20000
    lowercase: bool = True
    keep_punctuation: bool = True
    padding: str = "post"
    truncating: str = "post"
    limit_per_class: Optional[int] = None  # dùng cho smoke test (subset)


@dataclass
class ModelConfig:
    type: str = "lstm"
    embedding_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 1
    dropout: float = 0.5
    bidirectional: bool = False
    freeze_embeddings: bool = False


@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 64
    optimizer: str = "adam"
    learning_rate: float = 1e-3
    momentum: float = 0.9
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    early_stopping_patience: int = 3
    num_workers: int = 0
    device: str = "auto"
    tensorboard: bool = True
    amp: bool = True


@dataclass
class BaselineConfig:
    max_features: int = 50000
    ngram_max: int = 2
    C: float = 1.0
    max_iter: int = 1000


@dataclass
class Config:
    name: str = "lstm"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    models_dir: str = "models"
    runs_dir: str = "runs"
    reports_dir: str = "reports"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def path(self, p: Union[str, Path]) -> Path:
        """Đường dẫn tương đối được tính từ thư mục gốc project."""
        p = Path(p)
        return p if p.is_absolute() else ROOT / p

    @property
    def model_dir(self) -> Path:
        return self.path(self.models_dir) / self.name

    @property
    def report_dir(self) -> Path:
        return self.path(self.reports_dir) / self.name

    @property
    def run_dir(self) -> Path:
        return self.path(self.runs_dir) / self.name

    def validate(self) -> "Config":
        d, m, t = self.data, self.model, self.train
        if not 0 < d.val_ratio < 1:
            raise ValueError("data.val_ratio must be in (0, 1)")
        if d.max_length <= 0:
            raise ValueError("data.max_length must be > 0")
        if d.min_freq < 1:
            raise ValueError("data.min_freq must be >= 1")
        if d.padding not in ("pre", "post") or d.truncating not in ("pre", "post"):
            raise ValueError("data.padding/truncating must be 'pre' or 'post'")
        if d.limit_per_class is not None and d.limit_per_class < 2:
            raise ValueError("data.limit_per_class must be >= 2")
        if m.type not in MODEL_TYPES:
            raise ValueError(f"model.type must be one of {MODEL_TYPES}")
        if m.embedding_dim <= 0 or m.hidden_dim <= 0 or m.num_layers <= 0:
            raise ValueError("model dimensions and num_layers must be > 0")
        if not 0 <= m.dropout < 1:
            raise ValueError("model.dropout must be in [0, 1)")
        t.optimizer = str(t.optimizer).lower()
        if t.optimizer not in OPTIMIZER_TYPES:
            raise ValueError(f"train.optimizer must be one of {OPTIMIZER_TYPES}")
        if not 0 <= t.momentum < 1:
            raise ValueError("train.momentum must be in [0, 1)")
        if t.epochs < 1 or t.batch_size < 1 or t.learning_rate <= 0:
            raise ValueError("train.epochs, batch_size and learning_rate must be positive")
        if t.early_stopping_patience < 0:
            raise ValueError("train.early_stopping_patience must be >= 0")
        if t.device not in ("auto", "cpu", "cuda"):
            raise ValueError("train.device must be 'auto', 'cpu' or 'cuda'")
        b = self.baseline
        if b.max_features < 1 or b.ngram_max < 1 or b.C <= 0 or b.max_iter < 1:
            raise ValueError("baseline.max_features, ngram_max, C and max_iter must be positive")
        if self.seed < 0:
            raise ValueError("seed must be >= 0")
        return self


def _build(cls, values: Optional[Dict[str, Any]], where: str):
    values = values or {}
    allowed = {f.name for f in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in '{where}': {sorted(unknown)}")
    return cls(**values)


def config_from_dict(data: Dict[str, Any]) -> Config:
    data = dict(data or {})
    sections = {"data": DataConfig, "model": ModelConfig, "train": TrainConfig,
                "baseline": BaselineConfig}
    built = {k: _build(c, data.pop(k, None), k) for k, c in sections.items()}
    unknown = set(data) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")
    return Config(**data, **built).validate()


def load_config(path: Union[str, Path], overrides: Optional[Dict[str, Any]] = None) -> Config:
    """Đọc YAML; overrides dạng {'train.epochs': 1, 'seed': 7}."""
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    for key, value in (overrides or {}).items():
        node = data
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return config_from_dict(data)
