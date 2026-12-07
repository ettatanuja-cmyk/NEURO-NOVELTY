"""Model 3: EEG-Conformer (Conv Stem + Transformer Self-Attention Encoder) in PyTorch."""
from __future__ import annotations

from backend.models.torch_runtime import TORCH_AVAILABLE, nn, torch

if TORCH_AVAILABLE:
    class EEGConformer(nn.Module):
        def __init__(
            self,
            n_channels: int,
            n_samples: int,
            n_classes: int = 2,
            emb_size: int = 40,
            n_heads: int = 4,
            depth: int = 2,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            self.patch_embed = nn.Sequential(
                nn.Conv2d(1, emb_size, (1, 15), padding=(0, 7), bias=False),
                nn.Conv2d(emb_size, emb_size, (n_channels, 1), bias=False),
                nn.BatchNorm2d(emb_size),
                nn.ELU(),
                nn.AvgPool2d((1, 5), stride=(1, 5)),
                nn.Dropout(dropout),
            )
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=emb_size,
                nhead=n_heads,
                dim_feedforward=emb_size * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
            self.norm = nn.LayerNorm(emb_size)
            self.classifier = nn.Sequential(
                nn.Linear(emb_size, emb_size),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.Linear(emb_size, n_classes),
            )

        def forward(self, x):
            if x.ndim == 3:
                x = x.unsqueeze(1)
            x = self.patch_embed(x).squeeze(2)  # (B, E, T')
            x = x.transpose(1, 2)  # (B, T', E)
            x = self.transformer(x)
            x = self.norm(x.mean(dim=1))
            return self.classifier(x)
else:
    class EEGConformer:  # pragma: no cover - PyTorch unavailable stub
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("PyTorch runtime unavailable in this environment")
