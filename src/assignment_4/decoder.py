"""Question 1: the VAE decoder (generator network p(x|z))."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical

IMAGE_SIZE = 28
NUM_GREY_LEVELS = 256


class Decoder(nn.Module):
    """Deterministic map from latent vectors z to the parameters (logits) of p(x|z).

    output_type="bernoulli":   returns logits of shape (B, 1, 28, 28); sigmoid gives pixel probabilities.
    output_type="categorical": returns logits of shape (B, 256, 28, 28); softmax over dim 1 gives
                               a distribution over the 256 grey values for every pixel.
    """

    def __init__(self, latent_dim=32, hidden_dim=512, output_type="bernoulli"):
        super().__init__()
        if output_type not in ("bernoulli", "categorical"):
            raise ValueError(f"Unknown output_type: {output_type}")
        self.latent_dim = latent_dim
        self.output_type = output_type

        if output_type == "bernoulli":
            self.channels_per_pixel = 1
        else:
            self.channels_per_pixel = NUM_GREY_LEVELS

        self.hidden = nn.Linear(latent_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, IMAGE_SIZE * IMAGE_SIZE * self.channels_per_pixel)

    def forward(self, z):
        batch_size = z.size(0)
        hidden = F.relu(self.hidden(z))
        logits = self.output(hidden)
        return logits.view(batch_size, self.channels_per_pixel, IMAGE_SIZE, IMAGE_SIZE)

    def distribution(self, logits):
        """Wrap decoder logits in the output distribution over images."""
        if self.output_type == "bernoulli":
            return Bernoulli(logits=logits)  # sigmoid applied internally
        # Categorical expects the class dimension last: (B, 1, 28, 28, 256).
        logits_classes_last = logits.permute(0, 2, 3, 1).unsqueeze(1)
        return Categorical(logits=logits_classes_last)  # softmax applied internally

    @torch.no_grad()
    def sample_images(self, num_samples):
        """Sample z ~ N(0, I), decode, and sample pixel values from p(x|z).

        Returns images of shape (num_samples, 1, 28, 28) with values in [0, 1].
        """
        device = next(self.parameters()).device
        z = torch.randn(num_samples, self.latent_dim, device=device)
        pixel_samples = self.distribution(self(z)).sample()
        if self.output_type == "categorical":
            pixel_samples = pixel_samples.float() / (NUM_GREY_LEVELS - 1)
        return pixel_samples
