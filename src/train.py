"""Huấn luyện model (lstm | gru | bilstm) với các optimizer (adam | sgd | rmsprop) trên IMDb.

    python -m src.train --config configs/lstm.yaml
    python -m src.train --config configs/lstm_sgd.yaml
    python -m src.train --config configs/smoke.yaml --raw-dir <thư mục aclImdb>

Pipeline: collect -> split train/val (seed) -> vocabulary CHỈ từ train -> Dataset/DataLoader
          -> model -> Trainer (TensorBoard, early stopping) -> checkpoint + history.
Đầu ra: models/<name>/{best.pt,vocab.json,preprocessing_config.json},
        reports/<name>/{history.json,training_curves.png}, runs/<name>/ (TensorBoard).
"""

import argparse
import json
from typing import Any, Dict, Optional

from .config import Config, TrainConfig, load_config


def build_optimizer(model, t: TrainConfig):
    """Khởi tạo Optimizer theo cấu hình: adam | sgd (+ momentum) | rmsprop."""
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    opt_name = t.optimizer.lower()
    if opt_name == "adam":
        return torch.optim.Adam(params, lr=t.learning_rate, weight_decay=t.weight_decay)
    if opt_name == "sgd":
        return torch.optim.SGD(params, lr=t.learning_rate, momentum=t.momentum, weight_decay=t.weight_decay)
    if opt_name == "rmsprop":
        return torch.optim.RMSprop(params, lr=t.learning_rate, weight_decay=t.weight_decay)
    raise ValueError(f"Unsupported optimizer: {t.optimizer}")


def train(cfg: Config) -> Dict[str, Any]:
    from .data.dataset import (IMDBDataset, build_vocabulary, collect_samples, create_dataloader,
                               save_preprocessing_config, save_split_manifest, split_train_val)
    from .data.tokenizer import Tokenizer
    from .evaluation.visualization import plot_history
    from .models.baseline import subset
    from .models.factory import build_model
    from .training.checkpoint import save_checkpoint
    from .training.loss import get_loss
    from .training.trainer import Trainer
    from .utils.device import device_info, get_device
    from .utils.seed import set_seed
    from .utils.tensorboard import get_writer

    set_seed(cfg.seed)
    d, t = cfg.data, cfg.train
    device = get_device(t.device)
    print(f"[train] name={cfg.name} model={cfg.model.type} optimizer={t.optimizer} lr={t.learning_rate} device={device} {device_info()}")

    root = cfg.path(d.raw_dir)
    train_all = subset(collect_samples(root / "train"), d.limit_per_class)
    train_s, val_s = split_train_val(train_all, d.val_ratio, cfg.seed)
    tokenizer = Tokenizer(lowercase=d.lowercase, keep_punctuation=d.keep_punctuation)
    vocab = build_vocabulary(train_s, tokenizer, min_freq=d.min_freq, max_size=d.max_vocab_size)
    print(f"[train] train={len(train_s)} val={len(val_s)} vocab={len(vocab)}")

    def make(samples):
        return IMDBDataset(tokenizer, vocab, d.max_length, samples=samples, padding=d.padding,
                           truncating=d.truncating, return_lengths=True)

    train_loader = create_dataloader(make(train_s), t.batch_size, shuffle=True,
                                     num_workers=t.num_workers, seed=cfg.seed)
    val_loader = create_dataloader(make(val_s), t.batch_size, shuffle=False, num_workers=t.num_workers)

    model = build_model(cfg, vocab)
    n_params = model.count_parameters()
    print(f"[train] parameters: {n_params:,} (trainable {model.count_parameters(True):,})")
    optimizer = build_optimizer(model, t)

    out = cfg.model_dir
    out.mkdir(parents=True, exist_ok=True)
    vocab.save(out / "vocab.json")
    pre_path = out / "preprocessing_config.json"
    save_preprocessing_config(pre_path, tokenizer, vocab, d.max_length, cfg.seed, d.padding, d.truncating)
    preprocessing = json.loads(pre_path.read_text(encoding="utf-8"))
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    save_split_manifest(train_s, val_s, cfg.report_dir / "split_manifest.json", cfg.seed, d.val_ratio, root)

    writer = get_writer(cfg.run_dir, t.tensorboard)
    writer.add_text("config", json.dumps(cfg.to_dict(), indent=2))
    trainer = Trainer(model, optimizer, get_loss(), device, writer, t.grad_clip,
                      t.early_stopping_patience, amp=t.amp)

    best: Dict[str, Any] = {}

    def on_improve(epoch: int, row: Dict[str, float]) -> None:
        best.update(epoch=epoch, val_loss=row["val_loss"], val_acc=row["val_acc"])
        save_checkpoint(out / "best.pt", model, vocab, tokenizer, preprocessing, cfg.to_dict(),
                        epoch, row["val_acc"], row["val_loss"], list(trainer.history))

    history = trainer.fit(train_loader, val_loader, t.epochs, on_improve)
    writer.close()

    summary = {"model": cfg.model.type, "name": cfg.name, "optimizer": t.optimizer,
               "learning_rate": t.learning_rate, "momentum": t.momentum if t.optimizer == "sgd" else 0.0,
               "n_parameters": n_params, "n_train": len(train_s), "n_val": len(val_s), "vocab_size": len(vocab),
               "best_epoch": best.get("epoch"), "best_val_loss": best.get("val_loss"),
               "best_val_acc": best.get("val_acc"), "epochs_run": len(history),
               "amp_requested": t.amp, "amp_enabled": trainer.amp_enabled,
               "device": str(device), "config": cfg.to_dict(), "history": history}
    (cfg.report_dir / "history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_history(history, cfg.report_dir / "training_curves.png", title=f"{cfg.name} ({t.optimizer})")
    print(f"[train] best epoch {best.get('epoch')}  val_acc={best.get('val_acc'):.4f}  -> {out / 'best.pt'}")
    return summary


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="Train a sentiment model on IMDb")
    ap.add_argument("--config", default="configs/lstm.yaml")
    ap.add_argument("--raw-dir", default=None, help="override data.raw_dir (thư mục aclImdb)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--optimizer", choices=["adam", "sgd", "rmsprop"], default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--limit-per-class", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-tensorboard", action="store_true")
    args = ap.parse_args(argv)
    ov: Dict[str, Any] = {}
    if args.raw_dir:
        ov["data.raw_dir"] = args.raw_dir
    if args.epochs:
        ov["train.epochs"] = args.epochs
    if args.optimizer:
        ov["train.optimizer"] = args.optimizer
    if args.lr:
        ov["train.learning_rate"] = args.lr
    if args.limit_per_class:
        ov["data.limit_per_class"] = args.limit_per_class
    if args.device:
        ov["train.device"] = args.device
    if args.no_tensorboard:
        ov["train.tensorboard"] = False
    train(load_config(args.config, ov))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
