import torch
import torch.nn as nn
import torch.nn.functional as F

import data_trf as data
from question_6 import MultiHeadSelfAttention
from question_10 import input_target_batch

CONTEXT = 256
EMB = 300
HEADS = 6
DEPTH = 6
DROPOUT = 0.1


# Question 11
class CausalSelfAttention(MultiHeadSelfAttention):
    """Multi-head self-attention from question 6 with a causal mask."""

    def forward(self, x):
        batch, time, emb = x.size()
        heads = self.heads
        head_emb = emb // heads

        keys = self.to_keys(x).view(batch, time, heads, head_emb).transpose(1, 2)
        queries = self.to_queries(x).view(batch, time, heads, head_emb).transpose(1, 2)
        values = self.to_values(x).view(batch, time, heads, head_emb).transpose(1, 2)

        raw_weights = queries @ keys.transpose(-2, -1) / head_emb ** 0.5
        assert raw_weights.size() == (batch, heads, time, time)

        # Row i is the query, column j the key: mask every j > i (above the diagonal)
        rows, columns = torch.triu_indices(time, time, offset=1).to(x.device)
        raw_weights[..., rows, columns] = float("-inf")
        weights = torch.softmax(raw_weights, dim=-1)

        out = weights @ values
        out = out.transpose(1, 2).reshape(batch, time, emb)
        return self.unify_heads(out)


class TransformerBlock(nn.Module):
    def __init__(self, emb=EMB, heads=HEADS, dropout=DROPOUT):
        super().__init__()
        self.attention = CausalSelfAttention(emb, heads)
        self.norm1 = nn.LayerNorm(emb)
        self.norm2 = nn.LayerNorm(emb)
        self.feedforward = nn.Sequential(
            nn.Linear(emb, 4 * emb),
            nn.ReLU(),
            nn.Linear(4 * emb, emb),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm1(x + self.dropout(self.attention(x)))
        x = self.norm2(x + self.dropout(self.feedforward(x)))
        return x


class AutoregressiveTransformer(nn.Module):
    """Token + position embeddings -> causal transformer blocks -> logits at every time step."""

    def __init__(self, vocab_size, context=CONTEXT, emb=EMB, heads=HEADS, depth=DEPTH, dropout=DROPOUT):
        super().__init__()
        self.context = context
        self.embedding = nn.Embedding(vocab_size, emb)
        self.position_embedding = nn.Embedding(context, emb)
        self.blocks = nn.Sequential(*[TransformerBlock(emb, heads, dropout) for _ in range(depth)])
        self.linear = nn.Linear(emb, vocab_size)

    def forward(self, x):
        time = x.size(1)
        assert time <= self.context
        x = self.embedding(x)
        positions = torch.arange(time, device=x.device)
        x = x + self.position_embedding(positions)
        x = self.blocks(x)
        return self.linear(x)


def sequence_loss(logits, targets):
    # cross_entropy expects the class dimension second: (batch, vocab, time) vs (batch, time)
    return F.cross_entropy(logits.transpose(1, 2), targets)


if __name__ == "__main__":
    torch.manual_seed(0)
    (train, val), (i2c, c2i) = data.load_toy(final=False)
    model = AutoregressiveTransformer(len(i2c))
    model.eval()

    inputs, targets = input_target_batch(train, CONTEXT, 4)
    logits = model(inputs)
    assert logits.size() == (4, CONTEXT, len(i2c))
    print("Output size:", tuple(logits.size()))
    print("Loss at initialisation:", sequence_loss(logits, targets).item())

    # Changing token k must leave the outputs before k unchanged
    k = CONTEXT // 2
    changed = inputs.clone()
    changed[:, k] = (changed[:, k] + 1) % len(i2c)
    with torch.no_grad():
        before, after = model(inputs), model(changed)
    print("Positions < k unchanged:", torch.allclose(before[:, :k], after[:, :k], atol=1e-5))
    print("Positions >= k changed: ", not torch.allclose(before[:, k:], after[:, k:], atol=1e-5))
