import random

import torch
import torch.nn.functional as F

import data_trf as data
from questions_1_to_4 import BaselineModel, prepare_batch


def make_batches(x_data, y_data, batch_size):
    paired = sorted(zip(x_data, y_data), key=lambda pair: len(pair[0]))
    batches = []
    for i in range(0, len(paired), batch_size):
        chunk = paired[i : i + batch_size]
        batches.append(([x for x, _ in chunk], [y for _, y in chunk]))
    return batches


def evaluate(model, batches, w2i):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x_b, y_b in batches:
            xb = prepare_batch(x_b, w2i)
            yb = torch.tensor(y_b, dtype=torch.long)
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    return correct / total


def train(train_data, val_data, vocab_size, w2i, numcls, pool, epochs=5, batch_size=64, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    random.seed(seed)

    model = BaselineModel(vocab_size, numcls, pool=pool)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_batches = make_batches(*train_data, batch_size)
    val_batches = make_batches(*val_data, batch_size)

    val_accs = []
    for _ in range(epochs):
        random.shuffle(train_batches)
        model.train()
        for x_b, y_b in train_batches:
            xb = prepare_batch(x_b, w2i)
            yb = torch.tensor(y_b, dtype=torch.long)

            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()

        val_accs.append(evaluate(model, val_batches, w2i))

    return val_accs


def main():
    batch_size = 64
    lr = 1e-3
    epochs = 5
    pools = ["mean", "max", "select"]

    print(f"Hyperparameters: batch_size={batch_size}, lr={lr}, epochs={epochs}")

    tr, va, (i2w, w2i), numcls = data.load_imdb(final=False)
    print("\nIMDb:")
    for pool in pools:
        accs = train(tr, va, len(i2w), w2i, numcls, pool=pool, epochs=epochs, batch_size=batch_size, lr=lr, seed=0)
        formatted = ", ".join(f"E{i + 1}={acc:.4f}" for i, acc in enumerate(accs))
        print(f"  {pool:6s}: {formatted} (best={max(accs):.4f})")

    for name, loader, seeds in [
        ("IMDb-synth", data.load_imdb_synth, [0, 1, 2]),
        ("XOR", data.load_xor, [0, 1, 2, 3, 4]),
    ]:
        tr, va, (i2w, w2i), numcls = loader()
        print(f"\n{name}:")
        for pool in pools:
            runs = []
            for seed in seeds:
                accs = train(tr, va, len(i2w), w2i, numcls, pool=pool, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed)
                runs.append(f"s{seed}: E1={accs[0]:.4f}, E{epochs}={accs[-1]:.4f}, best={max(accs):.4f}")
            print(f"  {pool:6s}: " + " | ".join(runs))


if __name__ == "__main__":
    main()
