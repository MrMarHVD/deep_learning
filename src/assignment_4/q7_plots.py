"""Question 7: plot loss curves, reconstructions, and samples for the trained VAE."""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from data import mnist_loaders
from train import RESULTS_DIR, pick_device
from vae import VAE

RUN_NAME = "vae_bernoulli_z32"
PADDING = 2


def make_grid(images, rows, padding=PADDING):
    """Tile (N, 1, H, W) images into a single (H_total, W_total) array with white padding."""
    padded = F.pad(images[:, 0], (padding, padding, padding, padding), value=1.0)
    num_images, height, width = padded.shape
    columns = num_images // rows
    tiles = padded.view(rows, columns, height, width)
    return tiles.permute(0, 2, 1, 3).reshape(rows * height, columns * width)


def pick_one_per_digit(loader):
    """Return 10 images (one per digit class 0..9) from the validation loader."""
    found = {}
    for images, labels in loader:
        for img, label in zip(images, labels):
            digit = int(label.item())
            if digit not in found:
                found[digit] = img
        if len(found) == 10:
            break
    return torch.stack([found[d] for d in range(10)], dim=0)


def plot_loss_curves(history, out_path="q7_loss_curves.png"):
    train_loss = [entry["loss"] for entry in history["train_epoch"]]
    val_loss = [entry["loss"] for entry in history["validation_epoch"][1:]]
    epochs = list(range(1, len(train_loss) + 1))

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(epochs, train_loss, marker="o", markersize=3.5, linewidth=1.8, label="Train")
    ax.plot(epochs, val_loss, marker="s", markersize=3.5, linewidth=1.8, label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Negative ELBO (nats)")
    ax.set_title("VAE Training and Validation Loss (Bernoulli, z=32)")
    ax.set_xticks(epochs[::2] if len(epochs) > 10 else epochs)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


@torch.no_grad()
def plot_reconstructions_and_samples(model, validation_loader, device, out_path="q7_reconstructions_samples.png"):
    model.eval()
    originals = pick_one_per_digit(validation_loader).to(device)
    reconstructions = model.reconstruct(originals, use_mean=True)
    rec_grid = make_grid(torch.cat([originals, reconstructions], dim=0), rows=2)

    torch.manual_seed(0)
    samples = model.sample(16)
    sample_grid = make_grid(samples, rows=4)

    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )
    axes[0].imshow(rec_grid.cpu(), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Reconstructions (top: original, bottom: reconstructed)")
    axes[0].axis("off")

    axes[1].imshow(sample_grid.cpu(), cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Samples from trained model")
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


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
        f"Epoch 0 val loss: {history['validation_epoch'][0]['loss']:.2f} "
        f"(rec {history['validation_epoch'][0]['reconstruction']:.2f}, "
        f"kl {history['validation_epoch'][0]['kl']:.2f})"
    )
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

    plot_loss_curves(history)
    plot_reconstructions_and_samples(model, validation_loader, device)


if __name__ == "__main__":
    main()
