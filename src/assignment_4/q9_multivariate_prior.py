"""Question 9: VAE with a multivariate Gaussian prior, training, and latent plots."""

import json
import os

import numpy as np
import torch
from torch.distributions import MultivariateNormal, kl_divergence

from data import mnist_loaders
from q8_latent_space import encode_dataset, plot_latent_images, plot_latent_scatter
from train import RESULTS_DIR, pick_device, train
from vae import VAE
from vae_utils import sample

RUN_NAME = "vae_latent2_mvg"
PRIOR_MEAN = [2.0, -1.0]
PRIOR_COV = [[2.0, 1.2], [1.2, 1.0]]


def kl_multivariate(mean, log_variance, prior_mean, prior_precision, prior_logdet):
    """KL( N(mean, diag(exp(log_variance))) || N(prior_mean, prior_cov) ) per instance.

    Returns a tensor of shape (B,).
    """
    var = log_variance.exp()
    trace_term = (var * prior_precision.diagonal()).sum(dim=1)
    diff = prior_mean - mean
    quad_term = torch.einsum("bi,ij,bj->b", diff, prior_precision, diff)
    logdet_q = log_variance.sum(dim=1)
    dim = mean.size(1)
    return 0.5 * (trace_term + quad_term - dim + prior_logdet - logdet_q)


class MultivariatePriorVAE(VAE):
    def __init__(
        self,
        prior_mean,
        prior_cov,
        latent_dim=2,
        hidden_dim=512,
        output_type="bernoulli",
    ):
        super().__init__(
            latent_dim=latent_dim, hidden_dim=hidden_dim, output_type=output_type
        )
        prior_mean_t = torch.as_tensor(prior_mean, dtype=torch.float32)
        prior_cov_t = torch.as_tensor(prior_cov, dtype=torch.float32)
        self.register_buffer("prior_mean", prior_mean_t)
        self.register_buffer("prior_cov", prior_cov_t)
        self.register_buffer("prior_tril", torch.linalg.cholesky(prior_cov_t))
        self.register_buffer("prior_precision", torch.linalg.inv(prior_cov_t))
        self.register_buffer(
            "prior_logdet", torch.linalg.slogdet(prior_cov_t).logabsdet
        )

    def forward(self, images):
        mean, log_variance = self.encoder(images)
        z = sample(mean, log_variance)
        distribution = self.decoder.distribution(self.decoder(z))
        kl_term = kl_multivariate(
            mean,
            log_variance,
            self.prior_mean,
            self.prior_precision,
            self.prior_logdet,
        )
        return distribution, kl_term

    def prior_sample(self, num_samples, device):
        """Sample z ~ N(prior_mean, prior_cov) using the Cholesky reparametrisation."""
        eps = torch.randn(num_samples, self.latent_dim, device=device)
        return self.prior_mean + eps @ self.prior_tril.T


def verify_kl():
    """Verify closed-form kl_multivariate against torch.distributions.kl_divergence."""
    torch.manual_seed(42)
    q_mean = torch.randn(16, 2)
    q_logvar = torch.randn(16, 2) * 0.5
    p_mean = torch.tensor(PRIOR_MEAN, dtype=torch.float32)
    p_cov = torch.tensor(PRIOR_COV, dtype=torch.float32)
    p_prec = torch.linalg.inv(p_cov)
    p_logdet = torch.linalg.slogdet(p_cov).logabsdet

    ours = kl_multivariate(q_mean, q_logvar, p_mean, p_prec, p_logdet)
    q_cov = torch.diag_embed(q_logvar.exp())
    ref = kl_divergence(
        MultivariateNormal(q_mean, covariance_matrix=q_cov),
        MultivariateNormal(p_mean, covariance_matrix=p_cov),
    )
    max_err = (ours - ref).abs().max().item()
    assert max_err < 1e-4, f"KL mismatch: max_err={max_err}"
    print(f"KL self-check passed (max_abs_err={max_err:.2e})")


def main():
    verify_kl()

    config = {
        "output_type": "bernoulli",
        "latent_dim": 2,
        "hidden_dim": 512,
        "epochs": 30,
        "batch_size": 128,
        "lr": 1e-3,
        "seed": 0,
        "name": RUN_NAME,
        "prior_mean": PRIOR_MEAN,
        "prior_cov": PRIOR_COV,
    }
    torch.manual_seed(config["seed"])
    device = pick_device()
    print(f"device={device}  config={config}")

    train_loader, validation_loader, _ = mnist_loaders(
        config["batch_size"], seed=config["seed"]
    )
    model = MultivariatePriorVAE(
        prior_mean=PRIOR_MEAN,
        prior_cov=PRIOR_COV,
        latent_dim=config["latent_dim"],
        hidden_dim=config["hidden_dim"],
        output_type=config["output_type"],
    ).to(device)
    history = train(
        model, train_loader, validation_loader, config["epochs"], config["lr"], device
    )

    os.makedirs(RESULTS_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, f"{RUN_NAME}.pt"))
    with open(os.path.join(RESULTS_DIR, f"{RUN_NAME}_history.json"), "w") as f:
        json.dump({"config": config, "history": history}, f)
    print(f"Saved {RESULTS_DIR}/{RUN_NAME}.pt and {RESULTS_DIR}/{RUN_NAME}_history.json")

    final_train = history["train_epoch"][-1]
    final_val = history["validation_epoch"][-1]
    print(
        f"Final train (epoch {config['epochs']}): loss={final_train['loss']:.2f}, "
        f"rec={final_train['reconstruction']:.2f}, kl={final_train['kl']:.2f}"
    )
    print(
        f"Final val   (epoch {config['epochs']}): loss={final_val['loss']:.2f}, "
        f"rec={final_val['reconstruction']:.2f}, kl={final_val['kl']:.2f}"
    )

    z_means, labels, images = encode_dataset(model, validation_loader, device)
    emp_mean = z_means.mean(axis=0)
    emp_cov = np.cov(z_means, rowvar=False)
    emp_corr = np.corrcoef(z_means, rowvar=False)[0, 1]
    print(f"Empirical mean of validation posterior means: {emp_mean}")
    print(f"Empirical cov of validation posterior means:\n{emp_cov}")
    print(f"Empirical correlation: {emp_corr:.3f}")

    xlim, ylim = plot_latent_scatter(
        z_means,
        labels,
        "q9_latent_scatter.png",
        r"2D Latent Space (Multivariate Gaussian Prior)",
        prior_mean=PRIOR_MEAN,
        prior_cov=PRIOR_COV,
    )
    plot_latent_images(
        z_means,
        images,
        "q9_latent_images.png",
        r"2D Latent Space — Data Images (Multivariate Gaussian Prior)",
        xlim=xlim,
        ylim=ylim,
    )


if __name__ == "__main__":
    main()
