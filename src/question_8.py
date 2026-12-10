import itertools
import json
from multiprocessing import Pool

import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import MaxNLocator

from question_7 import run

# Tuning grid for simple self-attention + select pooling on XOR
LEARNING_RATES = [1e-4, 1e-3, 1e-2]
BATCH_SIZES = [4, 16, 64]
SEEDS = [0, 1, 2]
EPOCHS = 10
LOG_PATH = "question_8.log"


def run_configuration(configuration):
    position_embeddings, lr, batch_size, seed = configuration
    torch.set_num_threads(1)
    accuracies = run("XOR", full_attention=False, seed=seed, device="cpu",
                     position_embeddings=position_embeddings,
                     lr=lr, batch_size=batch_size, epochs=EPOCHS)
    return configuration, accuracies


def summarise(results):
    """Group runs by (position_embeddings, lr, batch_size) -> list of per-seed accuracy curves."""
    grouped = {}
    for (position_embeddings, lr, batch_size, seed), accuracies in results:
        grouped.setdefault((position_embeddings, lr, batch_size), []).append(accuracies)
    return grouped


def write_log(grouped):
    lines = ["Per-epoch validation accuracy per run:"]
    for (position_embeddings, lr, batch_size), runs in sorted(grouped.items()):
        for seed, accuracies in zip(SEEDS, runs):
            curve = " ".join(f"{accuracy:.3f}" for accuracy in accuracies)
            lines.append(f"pos={position_embeddings} lr={lr:g} batch={batch_size} seed={seed}: {curve}")
    lines += ["", "| Position embeddings | Learning rate | Batch size | Final val acc (mean) | Best seed |",
             "|---|---|---|---|---|"]
    for (position_embeddings, lr, batch_size), runs in sorted(grouped.items()):
        finals = [accuracies[-1] for accuracies in runs]
        lines.append(f"| {position_embeddings} | {lr:g} | {batch_size} "
                     f"| {sum(finals) / len(finals):.3f} | {max(finals):.3f} |")

    lines.append("")
    for position_embeddings in (False, True):
        best = max(((key, runs) for key, runs in grouped.items() if key[0] == position_embeddings),
                   key=lambda item: sum(accuracies[-1] for accuracies in item[1]) / len(item[1]))
        (_, lr, batch_size), runs = best
        mean_final = sum(accuracies[-1] for accuracies in runs) / len(runs)
        lines.append(f"Best with position_embeddings={position_embeddings}: "
                     f"lr={lr:g}, batch_size={batch_size}, mean final val acc={mean_final:.3f}")

    text = "\n".join(lines)
    print(text)
    with open(LOG_PATH, "w") as file:
        file.write(text + "\n")
    return text


def plot(grouped, path):
    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    titles = {False: "Without position embeddings", True: "With position embeddings"}
    colors = {False: "#257de0", True: "#f47230"}

    for axis, position_embeddings in zip(axes[:2], (False, True)):
        grid = torch.zeros(len(LEARNING_RATES), len(BATCH_SIZES))
        for row, lr in enumerate(LEARNING_RATES):
            for column, batch_size in enumerate(BATCH_SIZES):
                runs = grouped[(position_embeddings, lr, batch_size)]
                grid[row, column] = sum(accuracies[-1] for accuracies in runs) / len(runs)
        image = axis.imshow(grid, cmap="Blues", vmin=0.5, vmax=1.0, aspect="auto")
        for row in range(len(LEARNING_RATES)):
            for column in range(len(BATCH_SIZES)):
                value = grid[row, column].item()
                axis.text(column, row, f"{value:.2f}", ha="center", va="center",
                          color="white" if value > 0.8 else "#191919", fontsize=10)
        axis.set_xticks(range(len(BATCH_SIZES)), BATCH_SIZES)
        axis.set_yticks(range(len(LEARNING_RATES)), [f"{lr:g}" for lr in LEARNING_RATES])
        axis.set_xlabel("Batch size")
        if not position_embeddings:
            axis.set_ylabel("Learning rate")
        else:
            axis.tick_params(labelleft=False)
        axis.set_title(titles[position_embeddings])
    figure.colorbar(image, ax=axes[:2], label="Final val accuracy (mean over seeds)", shrink=0.85)

    curves_axis = axes[2]
    for position_embeddings in (False, True):
        (_, lr, batch_size), runs = max(
            ((key, runs) for key, runs in grouped.items() if key[0] == position_embeddings),
            key=lambda item: sum(accuracies[-1] for accuracies in item[1]) / len(item[1]))
        runs = torch.tensor(runs)
        epochs = range(1, runs.size(1) + 1)
        curves_axis.plot(epochs, runs.mean(dim=0), color=colors[position_embeddings], linewidth=2,
                         marker="o", markersize=4,
                         label=f"{titles[position_embeddings]}\n(lr={lr:g}, batch={batch_size})")
        curves_axis.fill_between(epochs, runs.min(dim=0).values, runs.max(dim=0).values,
                                 color=colors[position_embeddings], alpha=0.15, linewidth=0)
    curves_axis.axhline(0.5, color="#666666", linestyle="--", linewidth=1)
    curves_axis.set_ylim(0.4, 1.02)
    curves_axis.set_xlabel("Epoch")
    curves_axis.set_ylabel("Validation accuracy")
    curves_axis.set_title("Best configuration per variant")
    curves_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    curves_axis.grid(alpha=0.3)
    curves_axis.legend(frameon=False, fontsize=8, loc="upper left")
    for side in ("top", "right"):
        curves_axis.spines[side].set_visible(False)

    figure.suptitle("XOR, simple self-attention, select pooling "
                    f"({len(SEEDS)} seeds, {EPOCHS} epochs; shaded: min-max over seeds)", fontsize=10)
    figure.savefig(path, dpi=200, bbox_inches="tight")


def main():
    configurations = list(itertools.product((False, True), LEARNING_RATES, BATCH_SIZES, SEEDS))
    with Pool() as pool:
        results = pool.map(run_configuration, configurations)

    grouped = summarise(results)
    with open("question_8_results.json", "w") as file:
        json.dump([[list(key), runs] for key, runs in grouped.items()], file, indent=2)
    write_log(grouped)
    plot(grouped, "question_8.png")


if __name__ == "__main__":
    main()
