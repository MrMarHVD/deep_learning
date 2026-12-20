"""Question 8: plot the 2D latent space colored by class and replaced with actual images."""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Ellipse

from data import mnist_loaders
from train import RESULTS_DIR, pick_device
from vae import VAE

RUN_NAME = "vae_latent2"


@torch.no_grad()
def encode_dataset(model, loader, device):
    """Return posterior means (N, 2), integer labels (N,), and images (N, 28, 28)."""
    model.eval()
    all_means = []
    all_labels = []
    all_images = []
    for images, labels in loader:
        mean, _ = model.encoder(images.to(device))
        all_means.append(mean.cpu().numpy())
        all_labels.append(labels.numpy())
        all_images.append(images[:, 0].numpy())
    return (
        np.concatenate(all_means, axis=0),
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_images, axis=0),
    )


def compute_bounds(z_means, prior_mean=None, prior_cov=None, pad_frac=0.06):
    x_lo, x_hi = np.percentile(z_means[:, 0], [0.5, 99.5])
    y_lo, y_hi = np.percentile(z_means[:, 1], [0.5, 99.5])
    if prior_mean is not None and prior_cov is not None:
        prior_mean = np.asarray(prior_mean)
        prior_cov = np.asarray(prior_cov)
        std_x = 2.1 * np.sqrt(prior_cov[0, 0])
        std_y = 2.1 * np.sqrt(prior_cov[1, 1])
        x_lo = min(x_lo, prior_mean[0] - std_x)
        x_hi = max(x_hi, prior_mean[0] + std_x)
        y_lo = min(y_lo, prior_mean[1] - std_y)
        y_hi = max(y_hi, prior_mean[1] + std_y)
    dx = (x_hi - x_lo) * pad_frac
    dy = (y_hi - y_lo) * pad_frac
    return (float(x_lo - dx), float(x_hi + dx)), (float(y_lo - dy), float(y_hi + dy))


def add_covariance_ellipse(ax, mean, cov, n_std=2.0, **kwargs):
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    width, height = 2.0 * n_std * np.sqrt(eigvals)
    ellipse = Ellipse(xy=mean, width=width, height=height, angle=angle, fill=False, **kwargs)
    ax.add_patch(ellipse)


def plot_latent_scatter(
    z_means, labels, out_path, title, prior_mean=None, prior_cov=None
):
    xlim, ylim = compute_bounds(z_means, prior_mean=prior_mean, prior_cov=prior_cov)
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    cmap = plt.get_cmap("tab10", 10)
    sc = ax.scatter(
        z_means[:, 0],
        z_means[:, 1],
        c=labels,
        cmap=cmap,
        vmin=-0.5,
        vmax=9.5,
        s=6,
        alpha=0.65,
        edgecolors="none",
        rasterized=True,
    )
    cbar = fig.colorbar(sc, ax=ax, ticks=range(10))
    cbar.set_label("Digit class")

    if prior_mean is not None and prior_cov is not None:
        add_covariance_ellipse(
            ax,
            np.asarray(prior_mean),
            np.asarray(prior_cov),
            n_std=2.0,
            edgecolor="black",
            linestyle="--",
            linewidth=1.5,
            label=r"Prior $2\sigma$ contour",
        )
        ax.scatter(
            [prior_mean[0]],
            [prior_mean[1]],
            marker="x",
            s=70,
            linewidths=2.0,
            color="black",
            label="Prior mean",
            zorder=5,
        )
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(r"$z_1$")
    ax.set_ylabel(r"$z_2$")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")
    return xlim, ylim


def plot_latent_images(
    z_means, images, out_path, title, xlim, ylim, min_dist=None, zoom=0.55, seed=0
):
    span = max(xlim[1] - xlim[0], ylim[1] - ylim[0])
    if min_dist is None:
        min_dist = 0.048 * span

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(z_means))

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    ax.set_facecolor("white")

    selected_coords = []
    min_dist_sq = min_dist * min_dist
    for idx in order:
        x, y = z_means[idx, 0], z_means[idx, 1]
        if not (xlim[0] <= x <= xlim[1] and ylim[0] <= y <= ylim[1]):
            continue
        if selected_coords:
            coords_arr = np.asarray(selected_coords)
            dists_sq = (coords_arr[:, 0] - x) ** 2 + (coords_arr[:, 1] - y) ** 2
            if np.any(dists_sq < min_dist_sq):
                continue
        selected_coords.append((x, y))
        im = OffsetImage(images[idx], zoom=zoom, cmap="gray_r", interpolation="nearest")
        ab = AnnotationBbox(im, (x, y), frameon=False, pad=0.0)
        ax.add_artist(ab)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(r"$z_1$")
    ax.set_ylabel(r"$z_2$")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path} ({len(selected_coords)} images placed, min_dist={min_dist:.3f})")


def main():
    history_path = os.path.join(RESULTS_DIR, f"{RUN_NAME}_history.json")
    weights_path = os.path.join(RESULTS_DIR, f"{RUN_NAME}.pt")
    with open(history_path, "r") as f:
        saved = json.load(f)
    config = saved["config"]
    history = saved["history"]

    final_train = history["train_epoch"][-1]
    final_val = history["validation_epoch"][-1]
    print(f"Config: {config}")
    print(
        f"Final train (epoch {config['epochs']}): loss={final_train['loss']:.2f}, "
        f"rec={final_train['reconstruction']:.2f}, kl={final_train['kl']:.2f}"
    )
    print(
        f"Final val   (epoch {config['epochs']}): loss={final_val['loss']:.2f}, "
        f"rec={final_val['reconstruction']:.2f}, kl={final_val['kl']:.2f}"
    )

    device = pick_device()
    _, validation_loader, _ = mnist_loaders(config["batch_size"], seed=config["seed"])
    model = VAE(
        latent_dim=config["latent_dim"],
        hidden_dim=config["hidden_dim"],
        output_type=config["output_type"],
    ).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))

    z_means, labels, images = encode_dataset(model, validation_loader, device)
    emp_mean = z_means.mean(axis=0)
    emp_cov = np.cov(z_means, rowvar=False)
    print(f"Empirical mean of validation posterior means: {emp_mean}")
    print(f"Empirical cov of validation posterior means:\n{emp_cov}")

    xlim, ylim = plot_latent_scatter(
        z_means,
        labels,
        "q8_latent_scatter.png",
        r"2D Latent Space (Standard Normal Prior $\mathcal{N}(0, I)$)",
    )
    plot_latent_images(
        z_means,
        images,
        "q8_latent_images.png",
        r"2D Latent Space — Data Images (Standard Normal Prior $\mathcal{N}(0, I)$)",
        xlim=xlim,
        ylim=ylim,
    )


if __name__ == "__main__":
    main()
