import torch
import torch.nn as nn


# Question 6
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, emb=300, heads=6):
        super().__init__()
        assert emb % heads == 0, "emb must be divisible by heads"
        self.heads = heads

        self.to_keys = nn.Linear(emb, emb, bias=False)
        self.to_queries = nn.Linear(emb, emb, bias=False)
        self.to_values = nn.Linear(emb, emb, bias=False)
        self.unify_heads = nn.Linear(emb, emb)

    def forward(self, x):
        batch, time, emb = x.size()
        heads = self.heads
        head_emb = emb // heads

        keys = self.to_keys(x)
        queries = self.to_queries(x)
        values = self.to_values(x)

        # Split emb into heads: (batch, time, heads, head_emb) -> (batch, heads, time, head_emb)
        keys = keys.view(batch, time, heads, head_emb).transpose(1, 2)
        queries = queries.view(batch, time, heads, head_emb).transpose(1, 2)
        values = values.view(batch, time, heads, head_emb).transpose(1, 2)

        # Scaled attention weights, computed per head over the last two dims
        raw_weights = queries @ keys.transpose(-2, -1) / head_emb ** 0.5
        assert raw_weights.size() == (batch, heads, time, time)
        weights = torch.softmax(raw_weights, dim=-1)

        out = weights @ values
        assert out.size() == (batch, heads, time, head_emb)

        # Merge heads: (batch, time, heads, head_emb) -> (batch, time, emb)
        out = out.transpose(1, 2).reshape(batch, time, emb)
        return self.unify_heads(out)


if __name__ == "__main__":
    attention = MultiHeadSelfAttention(emb=300, heads=6)
    x = torch.randn(4, 10, 300)
    y = attention(x)
    assert y.size() == x.size()
    print("Output size:", tuple(y.size()))
