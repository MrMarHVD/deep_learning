import json
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import torch
import torch.nn as nn
import torch.nn.functional as F

import data_trf as data
from question_6 import MultiHeadSelfAttention

MAX_LENGTH = 256
EMB = 300
HEADS = 6

# Per-dataset settings: epochs, batch size, learning rate, number of seeds
SETTINGS = {
    "IMDb": dict(loader=data.load_imdb, epochs=3, batch_size=64, lr=1e-3, seeds=1),
    "IMDb-synth": dict(loader=data.load_imdb_synth, epochs=20, batch_size=32, lr=1e-3, seeds=3),
    "XOR": dict(loader=data.load_xor, epochs=20, batch_size=32, lr=1e-3, seeds=3),
}


def pad_batch(sequences, pad_index):
    sequences = [sequence[:MAX_LENGTH] for sequence in sequences]
    max_length = max(len(sequence) for sequence in sequences)
    padded = [sequence + [pad_index] * (max_length - len(sequence)) for sequence in sequences]
    return torch.tensor(padded, dtype=torch.long)


def simple_self_attention(x):
    raw_weights = x @ x.transpose(1, 2)
    weights = torch.softmax(raw_weights, dim=2)
    return weights @ x


class AttentionClassifier(nn.Module):
    """Embedding (+ optional position embedding) -> self-attention (simple or full) -> select pool -> linear."""

    def __init__(self, vocab_size, numcls, full_attention, position_embeddings=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMB)
        if position_embeddings:
            self.position_embedding = nn.Embedding(MAX_LENGTH, EMB)
        else:
            self.position_embedding = None
        if full_attention:
            self.attention = MultiHeadSelfAttention(EMB, HEADS)
        else:
            self.attention = simple_self_attention
        self.linear = nn.Linear(EMB, numcls)

    def forward(self, x):
        time = x.size(1)
        x = self.embedding(x)
        if self.position_embedding is not None:
            positions = torch.arange(time, device=x.device)
            # (time, emb) broadcasts over the batch dimension of (batch, time, emb)
            x = x + self.position_embedding(positions)
        x = self.attention(x)
        x = x[:, 0, :]
        return self.linear(x)


def accuracy(model, x_val, y_val, pad_index, device, batch_size=256):
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(x_val), batch_size):
            inputs = pad_batch(x_val[start:start + batch_size], pad_index).to(device)
            targets = torch.tensor(y_val[start:start + batch_size], device=device)
            correct += (model(inputs).argmax(dim=1) == targets).sum().item()
    model.train()
    return correct / len(x_val)


def run(dataset_name, full_attention, seed, device, position_embeddings=False, **overrides):
    """Train one model; overrides (epochs, batch_size, lr) replace the dataset's default SETTINGS."""
    settings = {**SETTINGS[dataset_name], **overrides}
    torch.manual_seed(seed)
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = settings["loader"]()
    pad_index = w2i[".pad"]

    model = AttentionClassifier(len(i2w), numcls, full_attention, position_embeddings).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    batch_size = settings["batch_size"]

    accuracies = []
    for epoch in range(settings["epochs"]):
        order = torch.randperm(len(x_train) // batch_size).tolist()
        for batch_index in order:
            start = batch_index * batch_size
            inputs = pad_batch(x_train[start:start + batch_size], pad_index).to(device)
            targets = torch.tensor(y_train[start:start + batch_size], device=device)

            loss = F.cross_entropy(model(inputs), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        accuracies.append(accuracy(model, x_val, y_val, pad_index, device))
        print(f"{dataset_name} full={full_attention} pos={position_embeddings} lr={settings['lr']} "
              f"batch={batch_size} seed={seed} epoch={epoch + 1} "
              f"val_acc={accuracies[-1]:.3f}", flush=True)
    return accuracies


def plot(results, path):
    colors = {"simple": "#257de0", "full": "#f47230"}
    labels = {"simple": "Simple self-attention", "full": "Full self-attention"}

    figure, axes = plt.subplots(1, len(results), figsize=(12, 3.8), sharey=True)
    for axis, (dataset_name, by_model) in zip(axes, results.items()):
        for model_name, runs in by_model.items():
            runs = torch.tensor(runs)
            epochs = range(1, runs.size(1) + 1)
            mean = runs.mean(dim=0)
            axis.plot(epochs, mean, color=colors[model_name], linewidth=2,
                      marker="o", markersize=4, label=labels[model_name])
            if runs.size(0) > 1:
                axis.fill_between(epochs, runs.min(dim=0).values, runs.max(dim=0).values,
                                  color=colors[model_name], alpha=0.15, linewidth=0)
        axis.axhline(0.5, color="#666666", linestyle="--", linewidth=1)
        axis.set_title(dataset_name)
        axis.set_xlabel("Epoch")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_ylim(0.4, 1.02)
        axis.grid(alpha=0.3)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)

    axes[0].set_ylabel("Validation accuracy")
    axes[-1].text(1, 0.47, "chance", color="#666666", fontsize=8, va="top")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", ncol=2, frameon=False)
    figure.text(0.5, -0.02, "Lines: mean over seeds; shaded: min-max over seeds. Select pooling.",
                ha="center", fontsize=8, color="#666666")
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(path, dpi=200, bbox_inches="tight")


def print_table(results):
    print("\n| Dataset | Attention | Final val acc (mean) | Final val acc (best seed) | Seeds |")
    print("|---|---|---|---|---|")
    for dataset_name, by_model in results.items():
        for model_name, runs in by_model.items():
            finals = [run_accuracies[-1] for run_accuracies in runs]
            print(f"| {dataset_name} | {model_name} | {sum(finals) / len(finals):.3f} "
                  f"| {max(finals):.3f} | {len(finals)} |")


def main():
    dataset_names = sys.argv[1:] or list(SETTINGS)
    results = {}
    for dataset_name in dataset_names:
        device = "mps" if dataset_name == "IMDb" and torch.backends.mps.is_available() else "cpu"
        results[dataset_name] = {}
        for model_name in ("simple", "full"):
            results[dataset_name][model_name] = [
                run(dataset_name, model_name == "full", seed, device)
                for seed in range(SETTINGS[dataset_name]["seeds"])
            ]

    with open("question_7_results.json", "w") as file:
        json.dump(results, file, indent=2)
    print_table(results)
    plot(results, "question_7.png")


if __name__ == "__main__":
    main()
