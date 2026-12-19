"""Question 1: plot samples from untrained decoders fed with standard normal z."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from decoder import Decoder

NUM_SAMPLES = 16
GRID_ROWS = 4
PADDING = 2


def make_grid(images, rows):
    """Tile (N, 1, H, W) images into a single (H_total, W_total) image with white padding."""
    padded = F.pad(images[:, 0], (PADDING, PADDING, PADDING, PADDING), value=1.0)
    num_images, height, width = padded.shape
    columns = num_images // rows
    tiles = padded.view(rows, columns, height, width)
    return tiles.permute(0, 2, 1, 3).reshape(rows * height, columns * width)


def plot_grid(images, title, ax):
    grid = make_grid(images, GRID_ROWS)
    ax.imshow(grid.cpu(), cmap="gray", vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")


def main():
    torch.manual_seed(0)
    bernoulli_decoder = Decoder(output_type="bernoulli")
    categorical_decoder = Decoder(output_type="categorical")

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.5))
    plot_grid(bernoulli_decoder.sample_images(NUM_SAMPLES), "Bernoulli (sigmoid)", axes[0])
    plot_grid(categorical_decoder.sample_images(NUM_SAMPLES), "Categorical (softmax, 256 levels)", axes[1])
    fig.suptitle("Samples from untrained decoders, z ~ N(0, I)")
    fig.tight_layout()
    fig.savefig("q1_samples.png", dpi=150)
    print("Saved q1_samples.png")


if __name__ == "__main__":
    main()
