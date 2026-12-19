import torch

import data_trf as data


# Question 10
def sample_batch(sequence, length, batch_size):
    with torch.no_grad():
        starts = torch.randint(0, sequence.size(0) - length + 1, (batch_size, 1))
        indices = starts + torch.arange(length)
        return sequence[indices].long()


def input_target_batch(sequence, length, batch_size, device="cpu"):
    batch = sample_batch(sequence, length + 1, batch_size).to(device)
    return batch[:, :-1], batch[:, 1:]


if __name__ == "__main__":
    (train, val), (i2c, c2i) = data.load_toy(final=False)
    inputs, targets = input_target_batch(train, 256, 4)
    assert inputs.size() == targets.size() == (4, 256)
    assert torch.equal(inputs[:, 1:], targets[:, :-1])
    print("Batch size:", tuple(inputs.size()))
    print("Input: ", repr("".join(i2c[c] for c in inputs[0, :60].tolist())))
    print("Target:", repr("".join(i2c[c] for c in targets[0, :60].tolist())))
