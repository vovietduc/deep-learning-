"""Training/validation loop with early stopping, AMP and TensorBoard logging."""

import time
from typing import Callable, Dict, List, Optional

import torch
from torch import nn

from .loss import batch_correct, to_target


class Trainer:
    """Train a model that accepts ``(input_ids, lengths)`` and returns logits."""

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, criterion: nn.Module,
                 device: torch.device, writer=None, grad_clip: Optional[float] = 1.0,
                 patience: int = 3, log: Callable[[str], None] = print, amp: bool = False):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = torch.device(device)
        self.writer = writer
        self.grad_clip = grad_clip
        self.patience = patience
        self.log = log
        self.amp_requested = bool(amp)
        self.amp_enabled = self.amp_requested and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.history: List[Dict[str, float]] = []
        if self.amp_requested and self.device.type != "cuda":
            self.log("[amp] requested but device is not CUDA; AMP disabled for this run")

    def run_epoch(self, loader, train: bool) -> Dict[str, float]:
        self.model.train(train)
        total_loss, correct, n = 0.0, 0, 0
        with torch.set_grad_enabled(train):
            for input_ids, lengths, labels in loader:
                input_ids = input_ids.to(self.device, non_blocking=self.device.type == "cuda")
                labels = labels.to(self.device, non_blocking=self.device.type == "cuda")
                self.optimizer.zero_grad(set_to_none=True) if train else None
                with torch.amp.autocast(device_type=self.device.type, enabled=self.amp_enabled):
                    logits = self.model(input_ids, lengths)
                    loss = self.criterion(logits, to_target(labels))
                if train:
                    self.scaler.scale(loss).backward()
                    if self.grad_clip:
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                bs = labels.size(0)
                total_loss += float(loss.detach().item()) * bs
                correct += batch_correct(logits.detach(), labels)
                n += bs
        if n == 0:
            raise ValueError("DataLoader is empty")
        return {"loss": total_loss / n, "acc": correct / n}

    def fit(self, train_loader, val_loader, epochs: int,
            on_improve: Optional[Callable[[int, Dict[str, float]], None]] = None) -> List[Dict[str, float]]:
        best_loss, bad_epochs = float("inf"), 0
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            tr = self.run_epoch(train_loader, train=True)
            va = self.run_epoch(val_loader, train=False)
            row = {"epoch": epoch, "train_loss": tr["loss"], "train_acc": tr["acc"],
                   "val_loss": va["loss"], "val_acc": va["acc"],
                   "lr": self.optimizer.param_groups[0]["lr"], "seconds": round(time.time() - t0, 2)}
            self.history.append(row)
            self._log_tensorboard(row)
            improved = va["loss"] < best_loss
            self.log(f"epoch {epoch:>2}/{epochs}  train_loss={tr['loss']:.4f} train_acc={tr['acc']:.4f}  "
                     f"val_loss={va['loss']:.4f} val_acc={va['acc']:.4f}  ({row['seconds']}s)"
                     + ("  *best*" if improved else ""))
            if improved:
                best_loss, bad_epochs = va["loss"], 0
                if on_improve:
                    on_improve(epoch, row)
            else:
                bad_epochs += 1
                if self.patience and bad_epochs >= self.patience:
                    self.log(f"early stopping: no val_loss improvement for {self.patience} epochs")
                    break
        return self.history

    def _log_tensorboard(self, row: Dict[str, float]) -> None:
        if self.writer is None:
            return
        e = int(row["epoch"])
        for tag, key in (("loss/train", "train_loss"), ("loss/val", "val_loss"),
                         ("accuracy/train", "train_acc"), ("accuracy/val", "val_acc"),
                         ("learning_rate", "lr")):
            self.writer.add_scalar(tag, row[key], e)
        self.writer.flush()
