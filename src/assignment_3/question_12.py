import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import data_trf as data
from question_10 import input_target_batch
from question_11 import CONTEXT, AutoregressiveTransformer, sequence_loss

BATCH_SIZE = 32
LR = 3e-4
WARMUP = 1000
CLIP = 1.0
TRAIN_STEPS = 2000
TRAIN_SIZE = 10_000_000
VAL_BATCHES = 1000
VAL_BATCH_SIZE = 16
LOG_PATH = "question_12.log"


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Question 12
def validation_bits(model, sequence, device, batches=VAL_BATCHES, batch_size=VAL_BATCH_SIZE):
    """Average -log2 p(t) of the target at the last position only."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for _ in range(batches):
            inputs, targets = input_target_batch(sequence, model.context, batch_size, device)
            log_probs = F.log_softmax(model(inputs)[:, -1, :], dim=-1)
            target_log_probs = log_probs.gather(1, targets[:, -1:]).squeeze(1)
            total += -target_log_probs.sum().item() / math.log(2)
    model.train()
    return total / (batches * batch_size)


def train(model, sequence, steps, device, batch_size=BATCH_SIZE, lr=LR, warmup=WARMUP, clip=CLIP,
          eval_every=None, on_eval=None):
    """Returns per-step training loss (bits per token) and gradient norm."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup))
    losses, gradient_norms = [], []

    model.train()
    for step in range(1, steps + 1):
        inputs, targets = input_target_batch(sequence, model.context, batch_size, device)
        loss = sequence_loss(model(inputs), targets)

        optimizer.zero_grad()
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        scheduler.step()

        losses.append(loss.item() / math.log(2))
        gradient_norms.append(gradient_norm.item())

        if step % 500 == 0:
            print(f"step={step} loss={losses[-1]:.3f} bits grad_norm={gradient_norms[-1]:.3f}", flush=True)
        if eval_every is not None and step % eval_every == 0:
            on_eval(step)

    return losses, gradient_norms


def main():
    torch.manual_seed(0)
    device = get_device()
    (train_data, val_data), (i2c, c2i) = data.load_toy(ntrain=TRAIN_SIZE, final=False)
    model = AutoregressiveTransformer(len(i2c)).to(device)

    before = validation_bits(model, val_data, device)
    print(f"Validation at initialisation: {before:.3f} bits", flush=True)

    train(model, train_data, TRAIN_STEPS, device)

    after = validation_bits(model, val_data, device)
    lines = [
        f"device={device} train_size={TRAIN_SIZE} context={CONTEXT} batch_size={BATCH_SIZE} lr={LR} warmup={WARMUP} clip={CLIP}",
        f"Validation estimate over {VAL_BATCHES} batches of {VAL_BATCH_SIZE} (last position only)",
        f"Uniform guess: {math.log2(len(i2c)):.3f} bits",
        f"At initialisation: {before:.3f} bits",
        f"After {TRAIN_STEPS} training batches: {after:.3f} bits",
    ]
    text = "\n".join(lines)
    print(text)
    with open(LOG_PATH, "w") as file:
        file.write(text + "\n")


if __name__ == "__main__":
    main()
