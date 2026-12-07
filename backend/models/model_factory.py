"""Unified factory and metadata registry for all 5 NeuroHome EEG models."""
from __future__ import annotations

from typing import Any, Dict

from backend.models.torch_runtime import TORCH_AVAILABLE
from backend.models.numpy_neural_fallback import NumpyEEGClassifier

if TORCH_AVAILABLE:
    from backend.models.eegnet import EEGNet
    from backend.models.shallow_convnet import ShallowConvNet
    from backend.models.eeg_conformer import EEGConformer
    from backend.models.cnn_bilstm import CNNBiLSTM
    from backend.models.cnn_bilstm_attention import CNNBiLSTMAttention


MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "eegnet": {
        "display_name": "EEGNet",
        "architecture": "Compact Temporal + Depthwise Spatial + Separable ConvNet",
        "description": "Compact convolutional architecture using temporal filtering followed by depthwise spatial convolutions and separable temporal feature extraction.",
        "has_attention": False,
    },
    "shallow_convnet": {
        "display_name": "Shallow ConvNet",
        "architecture": "Temporal Conv + Spatial Filter + Log-Power Pooling",
        "description": "Inspired by Filter Bank Common Spatial Patterns (FBCSP), extracting band-power log-variance features via temporal-spatial convolutions.",
        "has_attention": False,
    },
    "eeg_conformer": {
        "display_name": "EEG-Conformer",
        "architecture": "Convolutional Patch Embedding + Transformer Self-Attention",
        "description": "Combines local spatial-temporal convolutional patch embedding with multi-head Transformer encoder layers for global temporal dependency modeling.",
        "has_attention": True,
    },
    "cnn_bilstm": {
        "display_name": "CNN + BiLSTM",
        "architecture": "Spatial-Temporal CNN Stem + Bidirectional LSTM",
        "description": "Extracts local ERP features with spatial-temporal convolutions and models forward/backward temporal dynamics using a Bidirectional LSTM.",
        "has_attention": False,
    },
    "cnn_bilstm_attention": {
        "display_name": "CNN + BiLSTM + Attention",
        "architecture": "Spatial-Temporal CNN + Bidirectional LSTM + Temporal Attention",
        "description": "Extends CNN + BiLSTM with a learned additive temporal attention mechanism that weights informative ERP time windows (such as P300 peaks).",
        "has_attention": True,
    },
}


def build_pytorch_model(model_name: str, n_channels: int, n_samples: int, n_classes: int = 2):
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch runtime unavailable")
    mapping = {
        "eegnet": EEGNet,
        "shallow_convnet": ShallowConvNet,
        "eeg_conformer": EEGConformer,
        "cnn_bilstm": CNNBiLSTM,
        "cnn_bilstm_attention": CNNBiLSTMAttention,
    }
    if model_name not in mapping:
        raise ValueError(f"Unknown model: {model_name}")
    return mapping[model_name](n_channels=n_channels, n_samples=n_samples, n_classes=n_classes)


def build_fallback_model(model_name: str, n_channels: int, n_samples: int, n_classes: int = 2, seed: int = 42, hidden_dim: int = 96) -> NumpyEEGClassifier:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}")
    return NumpyEEGClassifier(
        model_name=model_name,
        n_channels=n_channels,
        n_samples=n_samples,
        n_classes=n_classes,
        hidden_dim=hidden_dim,
        seed=seed,
    )
