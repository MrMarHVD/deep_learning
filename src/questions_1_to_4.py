import torch
import torch.nn as nn


# Question 1
def prepare_batch(sliced_batch, w2i):
    pad_idx = w2i[".pad"]

    # 1. Find the maximum length
    max_length = max(len(review) for review in sliced_batch)

    # 2. Pad every review in sliced_batch to match max_length
    padded_batch = [
        review + [pad_idx] * (max_length - len(review))
        for review in sliced_batch
    ]

    # 3. Convert the padded batch to a tensor and return it
    batch = torch.tensor(padded_batch, dtype=torch.long)
    return batch


# Question 2 and 3
class BaselineModel(nn.Module):
    def __init__(self, vocab_size, numcls, pool="max"):
        super().__init__()
        self.pool = pool
        self.embedding = nn.Embedding(vocab_size, 300)
        self.linear = nn.Linear(300, numcls)

    def forward(self, x):
        # 1. Pass x through the embedding layer
        x = self.embedding(x)

        # 2. Global pooling
        if self.pool == "mean":
            x = x.mean(dim=1)
        elif self.pool == "max":
            x = x.max(dim=1)[0]
        elif self.pool == "select":
            x = x.select(dim=1, index=0)
        else:
            raise ValueError(f"Unknown pool type: {self.pool}")

        # 3. Linear projection
        x = self.linear(x)
        return x


# Question 4
class SelfAttentionModel(nn.Module):
    def __init__(self, vocab_size, numcls):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 300)
        self.linear = nn.Linear(300, numcls)

    def forward(self, x):
        # Embed the input sequence
        x = self.embedding(x)

        # Simple self-attention
        x_transposed = x.transpose(1, 2)
        raw_weights = x @ x_transposed
        weights = torch.softmax(raw_weights, dim=2)
        x = weights @ x

        # Global max pool and linear classification
        x_maxp = x.max(dim=1)[0]
        x = self.linear(x_maxp)
        return x
