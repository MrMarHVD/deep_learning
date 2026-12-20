"""Question 4: reparametrised sampling and KL divergence to the standard normal."""

import torch


def sample(mean, log_variance):
    """Sample z ~ N(mean, diag(exp(log_variance))) with the reparametrisation trick.

    Both arguments have shape (B, latent_dim). Gradients flow back into mean and
    log_variance; all randomness comes from eps, which has no parameters.
    """
    eps = torch.randn_like(mean)
    std = torch.exp(0.5 * log_variance)
    return mean + std * eps


def kl(mean, log_variance):
    """KL( N(mean, diag(exp(log_variance))) || N(0, I) ) for every instance in the batch.

    Closed form: 0.5 * sum_j ( sigma_j^2 + mu_j^2 - 1 - log sigma_j^2 ).
    Returns a tensor of shape (B,).
    """
    return 0.5 * torch.sum(
        log_variance.exp() + mean.pow(2) - 1.0 - log_variance, dim=1
    )
