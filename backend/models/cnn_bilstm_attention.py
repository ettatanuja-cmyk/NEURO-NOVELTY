"""Model 5: CNN + BiLSTM + Temporal Attention implemented in PyTorch."""
from __future__ import annotations

from backend.models.torch_runtime import TORCH_AVAILABLE, nn, torch

if TORCH_AVAILABLE:
    class TemporalAttention(nn.Module):
        def __init__(self, hidden_dim: int) -> None:
            super().__init__()
            self.proj = nn.Linear(hidden_dim, hidden_dim // 2)
            self.score = nn.Linear(hidden_dim // 2, 1, bias=False)

        def forward(self, seq_out):
            # seq_out: (B, T, D)
            energy = torch.tanh(self.proj(seq_out))
            weights = torch.softmax(self.score(energy), dim=1)  # (B, T, 1)
            context = torch.sum(weights * seq_out, dim=1)  # (B, D)
            return context, weights.squeeze(-1)


    class CNNBiLSTMAttention(nn.Module):
        def __init__(
            self,
            n_channels: int,
            n_samples: int,
            n_classes: int = 2,
            cnn_channels: int = 32,
            hidden_size: int = 48,
            num_layers: int = 1,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, cnn_channels, (1, 11), padding=(0, 5), bias=False),
                nn.BatchNorm2d(cnn_channels),
                nn.ELU(),
                nn.Conv2d(cnn_channels, cnn_channels, (n_channels, 1), bias=False),
                nn.BatchNorm2d(cnn_channels),
                nn.ELU(),
                nn.AvgPool2d((1, 4)),
                nn.Dropout(dropout),
            )
            self.bilstm = nn.LSTM(
                input_size=cnn_channels,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.attention = TemporalAttention(hidden_size * 2)
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_size * 2, n_classes),
            )

        def forward(self, x):
            if x.ndim == 3:
                x = x.unsqueeze(1)
            feats = self.cnn(x).squeeze(2).transpose(1, 2)
            seq_out, _ = self.bilstm(feats)
            context, _ = self.attention(seq_out)
            return self.classifier(context)
else:
    class CNNBiLSTMAttention:  # pragma: no cover - PyTorch unavailable stub
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("PyTorch runtime unavailable in this environment")
