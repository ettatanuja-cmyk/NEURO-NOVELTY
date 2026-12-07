"""Safe PyTorch runtime loader with explicit OS Application Control diagnostics."""
from __future__ import annotations

from typing import Any, Dict, Optional

TORCH_AVAILABLE = False
TORCH_ERROR: Optional[str] = None
torch: Any = None
nn: Any = None
F: Any = None

try:
    import torch as _torch
    import torch.nn as _nn
    import torch.nn.functional as _F

    torch = _torch
    nn = _nn
    F = _F
    TORCH_AVAILABLE = True
except Exception as exc:  # e.g., OSError [WinError 4551] on Windows App Control
    TORCH_AVAILABLE = False
    TORCH_ERROR = f"{type(exc).__name__}: {exc}"


def get_runtime_status() -> Dict[str, Any]:
    if TORCH_AVAILABLE and torch is not None:
        cuda_ok = bool(torch.cuda.is_available())
        return {
            "torch_available": True,
            "runtime_engine": "pytorch_cuda" if cuda_ok else "pytorch_cpu",
            "device": "cuda" if cuda_ok else "cpu",
            "torch_version": getattr(torch, "__version__", "unknown"),
            "cuda_available": cuda_ok,
            "torch_error": None,
        }
    return {
        "torch_available": False,
        "runtime_engine": "numpy_fallback",
        "device": "cpu",
        "torch_version": None,
        "cuda_available": False,
        "torch_error": TORCH_ERROR,
    }
