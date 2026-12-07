"""Model 1: EEGNet (Lawhern et al., 2018) implemented in PyTorch."""
from __future__ import annotations

from backend.models.torch_runtime import TORCH_AVAILABLE, nn

if TORCH_AVAILABLE:
    class EEGNet(nn.Module):
        def __init__(
            self,
            n_channels: int,
            n_samples: int,
            n_classes: int = 2,
            f1: int = 8,
            d_mult: int = 2,
            f2: int = 16,
            kern_length: int = 32,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            self.firstconv = nn.Sequential(
                nn.Conv2d(1, f1, (1, kern_length), padding=(0, kern_length // 2), bias=False),
                nn.BatchNorm2d(f1),
            )
            self.depthwise = nn.Sequential(
                nn.Conv2d(f1, f1 * d_mult, (n_channels, 1), groups=f1, bias=False),
                nn.BatchNorm2d(f1 * d_mult),
                nn.ELU(),
                nn.AvgPool2d((1, 4)),
                nn.Dropout(dropout),
            )
            self.separable = nn.Sequential(
                nn.Conv2d(f1 * d_mult, f1 * d_mult, (1, 16), padding=(0, 8), groups=f1 * d_mult, bias=False),
                nn.Conv2d(f1 * d_mult, f2, (1, 1), bias=False),
                nn.BatchNorm2d(f2),
                nn.ELU(),
                nn.AvgPool2d((1, 4)),
                nn.Dropout(dropout),
            )
            with _no_grad():
                dummy = _zeros(1, 1, n_channels, n_samples)
                feat_dim = self._forward_features(dummy).shape[1]
            self.classifier = nn.Linear(feat_dim, n_classes)

        def _forward_features(self, x):
            x = self.firstconv(x)
            x = self.depthwise(x)
            x = self.separable(x)
            return x.flatten(1)

        def forward(self, x):
            if x.ndim == 3:
                x = x.unsqueeze(1)
            feats = self._forward_features(x)
            return self.classifier(feats)

    def _no_grad():
        from backend.models.torch_runtime import torch
        return torch.no_grad()

    def _zeros(*shape):
        from backend.models.torch_runtime import torch
        return torch.zeros(*shape)
else:
    class EEGNet:  # pragma: no cover - PyTorch unavailable stub
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("PyTorch runtime unavailable in this environment")
