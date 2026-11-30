"""Image-conditioned local coordinate refiners for offline 3ET evaluation."""

import torch
from torch import nn


class LocalCNNResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(6, 16, 5, 2, 2),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 48, 3, 2, 1),
            nn.GroupNorm(4, 48),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(48 * 5 * 5, 64), nn.GELU(), nn.Linear(64, 2)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        return 8 * torch.tanh(self.head(self.features(x)))


class LocalHeatmapResidual(nn.Module):
    def __init__(self):
        super().__init__()

        def block(a, b):
            return nn.Sequential(
                nn.Conv2d(a, b, 3, padding=1),
                nn.GroupNorm(4, b),
                nn.GELU(),
                nn.Conv2d(b, b, 3, padding=1),
                nn.GroupNorm(4, b),
                nn.GELU(),
            )

        self.enc1 = block(6, 16)
        self.enc2 = block(16, 32)
        self.enc3 = block(32, 64)
        self.dec2 = block(96, 32)
        self.dec1 = block(48, 16)
        self.score = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        yy, xx = torch.meshgrid(
            torch.arange(-16, 17), torch.arange(-16, 17), indexing="ij"
        )
        self.register_buffer("xy", torch.stack([xx, yy], 0).float())

    def forward(self, x, return_logp=False):
        a = self.enc1(x)
        b = self.enc2(nn.functional.avg_pool2d(a, 2))
        c = self.enc3(nn.functional.avg_pool2d(b, 2))
        d = self.dec2(
            torch.cat(
                [
                    nn.functional.interpolate(
                        c, size=b.shape[-2:], mode="bilinear", align_corners=False
                    ),
                    b,
                ],
                1,
            )
        )
        d = self.dec1(
            torch.cat(
                [
                    nn.functional.interpolate(
                        d, size=a.shape[-2:], mode="bilinear", align_corners=False
                    ),
                    a,
                ],
                1,
            )
        )
        logits = self.score(d)[:, 0] - (self.xy**2).sum(0)[None] / 72.0
        logp = logits.flatten(1).log_softmax(-1)
        delta = logp.exp() @ self.xy.flatten(1).T
        return (delta, logp) if return_logp else delta
