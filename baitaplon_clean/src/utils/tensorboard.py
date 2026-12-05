"""Tạo TensorBoard writer. Nếu chưa cài tensorboard thì dùng writer rỗng (không lỗi)."""

import warnings
from pathlib import Path
from typing import Union


class NullWriter:
    """Có cùng giao diện tối thiểu với SummaryWriter nhưng không ghi gì."""

    def add_scalar(self, *args, **kwargs):
        pass

    def add_scalars(self, *args, **kwargs):
        pass

    def add_text(self, *args, **kwargs):
        pass

    def flush(self):
        pass

    def close(self):
        pass


def get_writer(log_dir: Union[str, Path], enabled: bool = True):
    """Quy ước log_dir: runs/<model>/<run_name>. Event logs không commit lên Git."""
    if not enabled:
        return NullWriter()
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception as exc:  # ImportError hoặc thiếu gói tensorboard
        warnings.warn(f"TensorBoard is unavailable ({exc}); training metrics will not be logged.")
        return NullWriter()
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(log_dir))
