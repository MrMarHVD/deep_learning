import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb

import data_trf as data
from question_10 import input_target_batch, sample_batch
from question_11 import CONTEXT, DEPTH, DROPOUT, EMB, HEADS, AutoregressiveTransformer
from question_12 import TRAIN_SIZE, get_device, validation_bits
from question_13 import SAMPLE_LENGTH, SEED_LENGTH, generate, to_text

STEPS = 20_000
EVAL_EVERY = 2_000
BATCH_SIZE = 32
LR = 3e-4
WARMUP = 1_000
CLIP = 1.0
CHECKPOINT_PATH = "question_14.pt"
LOG_PATH = "question_14.log"


# Question 14
def per_token_loss(logits, targets):
    """Cross entropy summed over all tokens, divided by the number of tokens, in bits."""
    total = F.cross_entropy(logits.transpose(1, 2), targets, reduction="sum")
    return total / targets.numel() / math.log(2)


def main():
    torch.manual_seed(0)
    device = get_device()
    (train_data, val_data), (i2c, c2i) = data.load_toy(ntrain=TRAIN_SIZE, final=False)
    model = AutoregressiveTransformer(len(i2c)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / WARMUP))

    config = dict(steps=STEPS, train_size=TRAIN_SIZE, batch_size=BATCH_SIZE, lr=LR, warmup=WARMUP, clip=CLIP, context=CONTEXT,
                  emb=EMB, heads=HEADS, depth=DEPTH, dropout=DROPOUT, device=device)
    wandb.init(project="dl-assignment-3", name="question-14", config=config)
    samples_table = wandb.Table(columns=["step", "validation_bits", "seed", "sample"])
    seed = sample_batch(val_data, SEED_LENGTH, 1)[0]
    log = open(LOG_PATH, "w")
    log.write(f"{config}\n\n")

    def evaluate(step):
        bits = validation_bits(model, val_data, device)
        text = to_text(generate(model, seed, SAMPLE_LENGTH, device), i2c)
        samples_table.add_data(step, bits, text[:SEED_LENGTH], text[SEED_LENGTH:])
        # Log a copy so the table in the W&B dashboard shows all rows so far
        wandb.log({"validation_bits": bits,
                   "samples": wandb.Table(columns=samples_table.columns, data=samples_table.data)}, step=step)
        entry = f"step={step} val={bits:.3f} bits\nseed:   {text[:SEED_LENGTH]!r}\nsample: {text[SEED_LENGTH:]!r}\n"
        print(entry, flush=True)
        log.write(entry + "\n")
        log.flush()
        torch.save(model.state_dict(), CHECKPOINT_PATH)

    evaluate(0)
    model.train()
    for step in range(1, STEPS + 1):
        inputs, targets = input_target_batch(train_data, model.context, BATCH_SIZE, device)
        loss = per_token_loss(model(inputs), targets)

        optimizer.zero_grad()
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        optimizer.step()
        scheduler.step()

        wandb.log({"train_bits_per_token": loss.item(), "gradient_norm": gradient_norm.item(),
                   "learning_rate": scheduler.get_last_lr()[0]}, step=step)
        if step % EVAL_EVERY == 0:
            evaluate(step)

    log.close()
    wandb.finish()


if __name__ == "__main__":
    main()
