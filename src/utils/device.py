"""Chọn thiết bị tính toán (CPU/CUDA)."""

from typing import Any, Dict


def get_device(preference: str = "auto"):
    """preference: 'auto' | 'cpu' | 'cuda'. 'auto' dùng GPU nếu có."""
    import torch

    preference = preference.lower()
    if preference not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be 'auto', 'cpu' or 'cuda'")
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' was requested but CUDA is not available")
    if preference == "auto":
        preference = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(preference)


def device_info() -> Dict[str, Any]:
    """Thông tin môi trường (ghi vào báo cáo để tái lập)."""
    info: Dict[str, Any] = {"torch": None, "cuda_available": False, "device_name": "cpu"}
    try:
        import torch
    except ImportError:
        return info
    info["torch"] = torch.__version__
    info["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
    return info
