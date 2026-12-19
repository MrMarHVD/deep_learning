import json

import matplotlib.pyplot as plt
import torch
import torch.distributions as dist
import torch.nn.functional as F

import data_trf as data
from question_10 import sample_batch
from question_11 import CONTEXT, AutoregressiveTransformer
from question_12 import TRAIN_SIZE, get_device, train, validation_bits

STEPS = 50_000
EVAL_EVERY = 10_000
SEED_LENGTH = 16
SAMPLE_LENGTH = 200
TEMPERATURE = 1.0
LOG_PATH = "question_13.log"


def sample(lnprobs, temperature=1.0):
    if temperature == 0.0:
        return lnprobs.argmax()
    p = F.softmax(lnprobs / temperature, dim=0)
    cd = dist.Categorical(p)
    return cd.sample()


# Question 13
def generate(model, seed, length, device, temperature=TEMPERATURE):
    model.eval()
    sequence = seed.to(device)
    with torch.no_grad():
        for _ in range(length):
            context = sequence[-model.context:]
            logits = model(context[None, :])
            next_token = sample(logits[0, -1, :], temperature)
            sequence = torch.cat([sequence, next_token[None]])
    model.train()
    return sequence


def to_text(sequence, i2c):
    return "".join(i2c[token] for token in sequence.tolist())


def smooth(values, window=200):
    values = torch.tensor(values)
    kernel = torch.ones(1, 1, window) / window
    return F.conv1d(values[None, None, :], kernel).squeeze().tolist()


def plot(losses, gradient_norms, evaluations, path):
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.8))

    loss_axis, norm_axis = axes
    offset = range(200, len(losses) + 1)
    loss_axis.plot(range(1, len(losses) + 1), losses, color="#257de0", alpha=0.2, linewidth=0.5)
    loss_axis.plot(offset, smooth(losses), color="#257de0", linewidth=2, label="Training (smoothed)")
    loss_axis.plot([step for step, _ in evaluations], [bits for _, bits in evaluations],
                   color="#f47230", linewidth=2, marker="o", markersize=4, label="Validation (last position)")
    loss_axis.set_xlabel("Batch")
    loss_axis.set_ylabel("Loss (bits per character)")
    loss_axis.legend(frameon=False)

    norm_axis.plot(range(1, len(gradient_norms) + 1), gradient_norms, color="#257de0", alpha=0.2, linewidth=0.5)
    norm_axis.plot(offset, smooth(gradient_norms), color="#257de0", linewidth=2)
    norm_axis.set_xlabel("Batch")
    norm_axis.set_ylabel("Gradient norm (before clipping)")

    for axis in axes:
        axis.grid(alpha=0.3)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)

    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight")


def main():
    torch.manual_seed(0)
    device = get_device()
    (train_data, val_data), (i2c, c2i) = data.load_toy(ntrain=TRAIN_SIZE, final=False)
    model = AutoregressiveTransformer(len(i2c)).to(device)

    seed = sample_batch(val_data, SEED_LENGTH, 1)[0]
    evaluations, samples = [], []
    log = open(LOG_PATH, "w")

    def evaluate(step):
        bits = validation_bits(model, val_data, device)
        text = to_text(generate(model, seed, SAMPLE_LENGTH, device), i2c)
        evaluations.append((step, bits))
        samples.append((step, text))
        entry = f"step={step} val={bits:.3f} bits\nseed:   {text[:SEED_LENGTH]!r}\nsample: {text[SEED_LENGTH:]!r}\n"
        print(entry, flush=True)
        log.write(entry + "\n")
        log.flush()

    evaluate(0)
    losses, gradient_norms = train(model, train_data, STEPS, device, eval_every=EVAL_EVERY, on_eval=evaluate)
    log.close()

    with open("question_13_results.json", "w") as file:
        json.dump({"evaluations": evaluations, "samples": samples,
                   "losses": losses, "gradient_norms": gradient_norms}, file)
    plot(losses, gradient_norms, evaluations, "question_13.png")


if __name__ == "__main__":
    main()
