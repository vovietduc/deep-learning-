import pytest

from src.config import config_from_dict, load_config
from src.utils.seed import set_seed
from src.utils.tensorboard import NullWriter, get_writer


@pytest.mark.parametrize(
    "name",
    [
        "default", "lstm", "gru", "bilstm", "baseline", "smoke",
        "lstm_adam", "lstm_sgd", "lstm_rmsprop",
        "gru_adam", "gru_sgd", "gru_rmsprop",
    ],
)
def test_all_shipped_configs_load(name):
    cfg = load_config(f"configs/{name}.yaml")
    assert cfg.name and cfg.model.type in ("lstm", "gru", "bilstm")
    assert cfg.train.optimizer in ("adam", "sgd", "rmsprop")


def test_models_share_split_and_training_hyperparameters():
    base = load_config("configs/lstm.yaml")
    for n in ("gru", "bilstm"):
        other = load_config(f"configs/{n}.yaml")
        assert other.data == base.data and other.train == base.train and other.seed == base.seed


def test_overrides_and_paths():
    cfg = load_config("configs/lstm.yaml", {"train.epochs": 1, "seed": 7, "train.optimizer": "sgd"})
    assert cfg.train.epochs == 1 and cfg.seed == 7 and cfg.train.optimizer == "sgd"
    assert cfg.model_dir.name == "lstm" and cfg.run_dir.parent.name == "runs"


@pytest.mark.parametrize("bad", [
    {"data": {"val_ratio": 1.5}}, {"model": {"type": "cnn"}}, {"train": {"epochs": 0}},
    {"train": {"optimizer": "adagrad"}}, {"train": {"momentum": 1.2}},
    {"model": {"dropout": 1.0}}, {"unknown_key": 1}, {"train": {"nope": 1}}, {"seed": -1},
])
def test_invalid_config_rejected(bad):
    with pytest.raises(ValueError):
        config_from_dict(bad)


def test_missing_config_file():
    with pytest.raises(FileNotFoundError):
        load_config("configs/does_not_exist.yaml")


def test_set_seed_reproducible_and_validates():
    import random
    import numpy as np

    set_seed(123)
    a = (random.random(), float(np.random.rand()))
    set_seed(123)
    assert a == (random.random(), float(np.random.rand()))
    with pytest.raises(ValueError):
        set_seed(-1)


def test_tensorboard_disabled_returns_null_writer(tmp_path):
    w = get_writer(tmp_path, enabled=False)
    assert isinstance(w, NullWriter)
    w.add_scalar("x", 1, 1)
    w.close()


def test_device_cpu():
    torch = pytest.importorskip("torch")
    from src.utils.device import get_device

    assert get_device("cpu") == torch.device("cpu")
    with pytest.raises(ValueError):
        get_device("tpu")
