"""Question 2: the VAE encoder q(z|x)."""

import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """Deterministic map from images (B, 1, 28, 28) to a diagonal Gaussian on z: (mean, log variance)."""

    def __init__(self, latent_dim=32, hidden_dim=512):
        super().__init__()
        self.hidden = nn.Linear(28 * 28, hidden_dim)
        self.output = nn.Linear(hidden_dim, 2 * latent_dim)

    def forward(self, images):
        hidden = F.relu(self.hidden(images.flatten(start_dim=1)))
        mean, log_variance = self.output(hidden).chunk(2, dim=1)
        return mean, log_variance
