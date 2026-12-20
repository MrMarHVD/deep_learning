"""Question 6: ELBO loss and training loop for the VAE.

Run from src/assignment_4:
    python train.py                      # Bernoulli, latent dim 32, 20 epochs
    python train.py --output-type categorical --epochs 5
    python train.py --latent-dim 2 --epochs 30 --name vae_latent2
"""

import argparse
import json
import os

import torch
from tqdm import tqdm

from data import mnist_loaders
from decoder import NUM_GREY_LEVELS
from vae import VAE

RESULTS_DIR = "results"


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_targets(images, output_type):
    """Turn [0, 1] greyscale images into values the output distribution is defined on."""
    if output_type == "bernoulli":
        return (images > 0.5).float()  # binarised MNIST
    return torch.round(images * (NUM_GREY_LEVELS - 1)).long()  # grey level 0..255


def elbo_loss(model, images):
    """Negative ELBO, averaged over the batch.

    Both terms are computed per instance (shape (B,)), summed, and only then
    averaged over the batch dimension.
    """
    distribution, kl_term = model(images)                       # kl_term: (B,)
    targets = to_targets(images, model.output_type)              # (B, 1, 28, 28)
    log_likelihood = distribution.log_prob(targets)              # (B, 1, 28, 28)
    reconstruction = -log_likelihood.flatten(start_dim=1).sum(dim=1)  # (B,)
    loss_per_instance = reconstruction + kl_term                 # (B,)
    return loss_per_instance.mean(), reconstruction.mean(), kl_term.mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0}
    count = 0
    for images, _ in loader:
        images = images.to(device)
        loss, reconstruction, kl_term = elbo_loss(model, images)
        batch = images.size(0)
        total["loss"] += loss.item() * batch
        total["reconstruction"] += reconstruction.item() * batch
        total["kl"] += kl_term.item() * batch
        count += batch
    model.train()
    return {key: value / count for key, value in total.items()}


def train(model, train_loader, validation_loader, epochs, lr, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train_batch_loss": [], "train_epoch": [], "validation_epoch": []}

    history["validation_epoch"].append(evaluate(model, validation_loader, device))
    print(f"epoch 0  validation loss {history['validation_epoch'][-1]['loss']:.2f}")

    for epoch in range(1, epochs + 1):
        model.train()
        sums = {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0}
        for images, _ in tqdm(train_loader, desc=f"epoch {epoch}", leave=False):
            images = images.to(device)
            loss, reconstruction, kl_term = elbo_loss(model, images)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            history["train_batch_loss"].append(loss.item())
            sums["loss"] += loss.item()
            sums["reconstruction"] += reconstruction.item()
            sums["kl"] += kl_term.item()

        num_batches = len(train_loader)
        history["train_epoch"].append({k: v / num_batches for k, v in sums.items()})
        history["validation_epoch"].append(evaluate(model, validation_loader, device))
        print(
            f"epoch {epoch}  train loss {history['train_epoch'][-1]['loss']:.2f}  "
            f"validation loss {history['validation_epoch'][-1]['loss']:.2f}  "
            f"(rec {history['validation_epoch'][-1]['reconstruction']:.2f}, "
            f"kl {history['validation_epoch'][-1]['kl']:.2f})"
        )
    return history


def save_run(model, history, args):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, f"{args.name}.pt"))
    with open(os.path.join(RESULTS_DIR, f"{args.name}_history.json"), "w") as f:
        json.dump({"config": vars(args), "history": history}, f)
    print(f"Saved {RESULTS_DIR}/{args.name}.pt and {RESULTS_DIR}/{args.name}_history.json")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-type", default="bernoulli", choices=["bernoulli", "categorical"])
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=None)
    args = parser.parse_args(argv)
    if args.name is None:
        args.name = f"vae_{args.output_type}_z{args.latent_dim}"
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"device={device}  config={vars(args)}")

    train_loader, validation_loader, _ = mnist_loaders(args.batch_size, seed=args.seed)
    model = VAE(args.latent_dim, args.hidden_dim, args.output_type).to(device)
    history = train(model, train_loader, validation_loader, args.epochs, args.lr, device)
    save_run(model, history, args)


if __name__ == "__main__":
    main()
