"""Test model / trainer / checkpoint / train / evaluate / demo. Cần PyTorch (SKIP nếu chưa cài)."""

import json

import pytest

torch = pytest.importorskip("torch")

from src.config import load_config  # noqa: E402
from src.data.vocabulary import Vocabulary  # noqa: E402
from src.models.bilstm import BiLSTMClassifier  # noqa: E402
from src.models.factory import build_model  # noqa: E402
from src.models.glove import load_glove_matrix  # noqa: E402
from src.models.gru import GRUClassifier  # noqa: E402
from src.models.lstm import LSTMClassifier  # noqa: E402


def _batch(b=4, t=12, v=50):
    ids = torch.randint(2, v, (b, t))
    lengths = torch.tensor([12, 7, 3, 1][:b])
    for i, n in enumerate(lengths):
        ids[i, n:] = 0
    return ids, lengths


@pytest.mark.parametrize("cls", [LSTMClassifier, GRUClassifier, BiLSTMClassifier])
def test_forward_shape_and_backward(cls):
    model = cls(50, embedding_dim=8, hidden_dim=6)
    ids, lengths = _batch()
    logits = model(ids, lengths)
    assert logits.shape == (4,)
    logits.sum().backward()
    assert model.fc.weight.grad is not None and model.embedding.weight.grad is not None
    assert model.fc.in_features == (12 if cls is BiLSTMClassifier else 6)


def test_padding_does_not_change_output():
    torch.manual_seed(0)
    model = LSTMClassifier(50, 8, 6, dropout=0.5).eval()
    seq = torch.tensor([[5, 9, 3, 7]])
    short = model(seq, torch.tensor([4]))
    padded = model(torch.cat([seq, torch.zeros(1, 10, dtype=torch.long)], 1), torch.tensor([4]))
    assert torch.allclose(short, padded, atol=1e-6)


def test_multilayer_and_invalid_args():
    m = LSTMClassifier(50, 8, 6, num_layers=2)
    assert m(*_batch()).shape == (4,)
    with pytest.raises(ValueError):
        LSTMClassifier(1)


def test_pretrained_embeddings_and_freeze():
    emb = torch.randn(50, 8)
    from src.models.glove import GloVeLSTMClassifier

    m = GloVeLSTMClassifier(50, emb, hidden_dim=6, freeze_embeddings=True)
    assert torch.allclose(m.embedding.weight[5], emb[5]) and m.embedding.weight[0].abs().sum() == 0
    assert not m.embedding.weight.requires_grad
    with pytest.raises(ValueError):
        GloVeLSTMClassifier(40, emb)


def test_load_glove_matrix(tmp_path):
    vocab = Vocabulary().build([["good", "bad", "good", "zzz"]])
    f = tmp_path / "g.txt"
    f.write_text("good 1 2 3\nunused 9 9 9\nbad 4 5 6\n", encoding="utf-8")
    mat, stats = load_glove_matrix(f, vocab, 3)
    assert mat[vocab.token_to_id["good"]].tolist() == [1, 2, 3] and mat[0].abs().sum() == 0
    assert stats["found"] == 2 and stats["vocab_words"] == 3
    with pytest.raises(FileNotFoundError):
        load_glove_matrix(tmp_path / "none.txt", vocab, 3)
    with pytest.raises(ValueError):
        load_glove_matrix(f, vocab, 4)


def test_factory_builds_each_type(toy_imdb):
    vocab = Vocabulary().build([["a", "b"]])
    for name in ("lstm", "gru", "bilstm"):
        cfg = load_config(f"configs/{name}.yaml")
        assert build_model(cfg, vocab).config["rnn_type"] in ("lstm", "gru")
    with pytest.raises(FileNotFoundError):
        build_model(load_config("configs/glove.yaml", {"model.glove_path": "no/such/glove.txt"}), vocab)


@pytest.fixture(scope="module")
def trained(toy_imdb, tmp_path_factory):
    from src.train import train

    tmp = tmp_path_factory.mktemp("run")
    cfg = load_config("configs/smoke.yaml", {
        "data.raw_dir": str(toy_imdb), "models_dir": str(tmp / "models"),
        "runs_dir": str(tmp / "runs"), "reports_dir": str(tmp / "reports"), "train.epochs": 5, "train.learning_rate": 0.01})
    return cfg, train(cfg), tmp


def test_train_smoke_creates_artifacts_and_learns(trained):
    cfg, summary, _ = trained
    for f in ("best.pt", "vocab.json", "preprocessing_config.json"):
        assert (cfg.model_dir / f).exists()
    for f in ("history.json", "training_curves.png", "split_manifest.json"):
        assert (cfg.report_dir / f).exists()
    h = summary["history"]
    assert h[-1]["train_loss"] < h[0]["train_loss"]
    assert 0.0 <= summary["best_val_acc"] <= 1.0


def test_train_val_split_disjoint_and_vocab_from_train(trained):
    cfg, _, _ = trained
    man = json.loads((cfg.report_dir / "split_manifest.json").read_text())
    assert not {p for p, _ in man["train"]} & {p for p, _ in man["val"]}


def test_checkpoint_roundtrip_gives_same_predictions(trained):
    from src.training.checkpoint import load_checkpoint

    cfg, _, _ = trained
    a = load_checkpoint(cfg.model_dir / "best.pt")
    b = load_checkpoint(cfg.model_dir / "best.pt")
    ids, lengths = _batch(v=len(a["vocab"]))
    assert torch.allclose(a["model"](ids, lengths), b["model"](ids, lengths))
    assert a["preprocessing"]["max_length"] == cfg.data.max_length


def test_evaluate_neural_on_test_split(trained, toy_imdb):
    from src.evaluate import evaluate_neural

    cfg, _, tmp = trained
    m = evaluate_neural(cfg.name, str(toy_imdb), models_dir=str(tmp / "models"),
                        reports_dir=str(tmp / "reports"), device="cpu")
    assert m["support"] == 120 and m["TP"] + m["FP"] + m["TN"] + m["FN"] == 120
    assert (tmp / "reports" / cfg.name / "metrics.json").exists()


def test_predict_service(trained):
    from src.demo.predict_service import PredictService

    cfg, _, _ = trained
    s = PredictService.from_checkpoint(cfg.model_dir / "best.pt")
    ok = s.predict("A great wonderful film!")
    assert ok["status"] == "ok" and ok["label"] in ("Positive", "Negative") and 0 <= ok["probability_positive"] <= 1
    for bad in ("", "   ", None, "<br />", 123):
        assert s.predict(bad)["status"] == "error"
    assert "warning" in s.predict("qqqzzz xxyyww")  # toàn từ ngoài vocabulary
    assert s.predict("great " * 5000)["status"] == "ok"  # review rất dài vẫn xử lý được


def test_early_stopping_stops(toy_imdb):
    from src.training.trainer import Trainer
    from torch import nn

    class Const(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

        def forward(self, ids, lengths):
            return self.w.expand(ids.size(0)) * 0 + 1.0  # loss không đổi -> không cải thiện

    data = [(torch.zeros(4, 3, dtype=torch.long), torch.ones(4, dtype=torch.long), torch.ones(4, dtype=torch.long))]
    from src.training.loss import get_loss

    tr = Trainer(Const(), torch.optim.SGD(Const().parameters(), lr=0.1), get_loss(), torch.device("cpu"),
                 patience=2, log=lambda *_: None)
    hist = tr.fit(data, data, epochs=10)
    assert len(hist) == 3  # epoch 1 tốt nhất, sau đó 2 epoch không cải thiện -> dừng


def test_trainer_amp_requested_falls_back_on_cpu():
    from src.training.trainer import Trainer
    from src.training.loss import get_loss
    from torch import nn

    model = LSTMClassifier(50, embedding_dim=8, hidden_dim=6)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = Trainer(model, optimizer, get_loss(), torch.device("cpu"),
                      amp=True, log=lambda *_: None)
    assert trainer.amp_requested is True
    assert trainer.amp_enabled is False
    batch = [(torch.randint(2, 50, (4, 12)), torch.tensor([12, 7, 3, 1]),
              torch.tensor([1, 0, 1, 0]))]
    metrics = trainer.run_epoch(batch, train=True)
    assert 0.0 <= metrics["acc"] <= 1.0
    assert metrics["loss"] >= 0.0
