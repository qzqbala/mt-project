import torch
import torch.nn as nn
import math

class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V, mask=None):
        """
        Q, K, V: [batch, heads, seq_len, d_k]
        mask: [batch, 1, 1, seq_len] or None
        """
        d_k = Q.size(-1)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, V)

        return output, attn_weights
    
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size=512, heads=8):
        super().__init__()

        assert embed_size % heads == 0

        self.embed_size = embed_size
        self.heads = heads
        self.d_k = embed_size // heads

        self.W_q = nn.Linear(embed_size, embed_size)
        self.W_k = nn.Linear(embed_size, embed_size)
        self.W_v = nn.Linear(embed_size, embed_size)

        self.attention = ScaledDotProductAttention()
        self.fc_out = nn.Linear(embed_size, embed_size)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        Q = Q.view(batch_size, -1, self.heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.heads, self.d_k).transpose(1, 2)

        out, attn = self.attention(Q, K, V, mask)

        out = out.transpose(1, 2).contiguous()
        out = out.view(batch_size, -1, self.embed_size)

        return self.fc_out(out)
