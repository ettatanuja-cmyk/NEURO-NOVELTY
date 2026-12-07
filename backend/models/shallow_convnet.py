"""Model 2: Shallow ConvNet (Schirrmeister et al., 2017) implemented in PyTorch."""
from __future__ import annotations

from backend.models.torch_runtime import TORCH_AVAILABLE, nn, torch

if TORCH_AVAILABLE:
    class ShallowConvNet(nn.Module):
        def __init__(
            self,
            n_channels: int,
            n_samples: int,
            n_classes: int = 2,
            n_filters: int = 24,
            kern_length: int = 25,
            pool_len: int = 20,
            pool_stride: int = 5,
            dropout: float = 0.3,
        ) -> None:
            super().__init__()
            self.temporal = nn.Conv2d(1, n_filters, (1, kern_length), bias=False)
            self.spatial = nn.Conv2d(n_filters, n_filters, (n_channels, 1), bias=False)
            self.bn = nn.BatchNorm2d(n_filters)
            self.pool = nn.AvgPool2d((1, pool_len), stride=(1, pool_stride))
            self.drop = nn.Dropout(dropout)
            with torch.no_grad():
                dummy = torch.zeros(1, 1, n_channels, n_samples)
                feat_dim = self._forward_features(dummy).shape[1]
            self.classifier = nn.Linear(feat_dim, n_classes)

        def _forward_features(self, x):
            x = self.temporal(x)
            x = self.spatial(x)
            x = self.bn(x)
            x = torch.square(x)
            x = self.pool(x)
            x = torch.log(torch.clamp(x, min=1e-6))
            x = self.drop(x)
            return x.flatten(1)

        def forward(self, x):
            if x.ndim == 3:
                x = x.unsqueeze(1)
            return self.classifier(self._forward_features(x))
else:
    class ShallowConvNet:  # pragma: no cover - PyTorch unavailable stub
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("PyTorch runtime unavailable in this environment")
