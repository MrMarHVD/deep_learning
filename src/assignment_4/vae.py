"""Question 5: the full VAE, combining the Encoder q(z|x) and the Decoder p(x|z)."""

import torch
import torch.nn as nn

from decoder import Decoder, NUM_GREY_LEVELS
from encoder import Encoder
from vae_utils import kl, sample


class VAE(nn.Module):
    def __init__(self, latent_dim=32, hidden_dim=512, output_type="bernoulli"):
        super().__init__()
        self.latent_dim = latent_dim
        self.output_type = output_type
        self.encoder = Encoder(latent_dim=latent_dim, hidden_dim=hidden_dim)
        self.decoder = Decoder(
            latent_dim=latent_dim, hidden_dim=hidden_dim, output_type=output_type
        )

    def forward(self, images):
        """Training pass: x -> q(z|x) -> z (reparametrised) -> p(x|z).

        Returns the output distribution on image space and the per-instance
        KL term (shape (B,)) needed for the ELBO.
        """
        mean, log_variance = self.encoder(images)
        z = sample(mean, log_variance)
        distribution = self.decoder.distribution(self.decoder(z))
        return distribution, kl(mean, log_variance)

    def prior_sample(self, num_samples, device):
        """z ~ p(z). Standard normal here; overridden for other priors."""
        return torch.randn(num_samples, self.latent_dim, device=device)

    @torch.no_grad()
    def sample(self, num_samples):
        """Evaluation: sample z from the prior, decode, sample pixels from p(x|z).

        Returns images of shape (num_samples, 1, 28, 28) with values in [0, 1].
        """
        device = next(self.parameters()).device
        z = self.prior_sample(num_samples, device)
        images = self.decoder.distribution(self.decoder(z)).sample()
        return to_unit_range(images, self.output_type)

    @torch.no_grad()
    def reconstruct(self, images, use_mean=True):
        """Encode and decode images (for showing reconstructions).

        With use_mean=True we decode the posterior mean and return the expected
        pixel values, which gives cleaner pictures than sampling noisy pixels.
        """
        mean, log_variance = self.encoder(images)
        z = mean if use_mean else sample(mean, log_variance)
        distribution = self.decoder.distribution(self.decoder(z))
        if self.output_type == "bernoulli":
            return distribution.probs
        levels = torch.arange(NUM_GREY_LEVELS, device=images.device, dtype=torch.float)
        return (distribution.probs * levels).sum(-1) / (NUM_GREY_LEVELS - 1)


def to_unit_range(pixel_samples, output_type):
    if output_type == "categorical":
        return pixel_samples.float() / (NUM_GREY_LEVELS - 1)
    return pixel_samples
