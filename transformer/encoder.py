import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from attention import MultiHeadAttention
from positional_encoding import PositionalEncoding

class FeedForward(nn.Module):
    def __init__(self, embed_size=512, expansion=4):
        super().__init__()
        self.fc1 = nn.Linear(embed_size, embed_size * expansion)
        self.fc2 = nn.Linear(embed_size * expansion, embed_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


class EncoderLayer(nn.Module):
    def __init__(self, embed_size=512, heads=8, dropout=0.1):
        super().__init__()

        self.attention = MultiHeadAttention(embed_size, heads)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)

        self.ffn = FeedForward(embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_out = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_out))

        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out)) # feed forward and add and norm

        return x


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_size=512,
        num_layers=4,
        heads=8,
        dropout=0.1,
        max_len=5000
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.positional_encoding = PositionalEncoding(embed_size, max_len)

        self.layers = nn.ModuleList(
            [
                EncoderLayer(embed_size, heads, dropout)
                for _ in range(num_layers)
            ]
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_mask=None):
        x = self.embedding(src)
        x = self.positional_encoding(x)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, src_mask)

        return x


if __name__ == "__main__":
    batch_size = 32
    src_len = 15
    vocab_size = 8000

    encoder = TransformerEncoder(vocab_size)

    src = torch.randint(0, vocab_size, (batch_size, src_len))
    output = encoder(src)
    
    print(f"Input shape: {src.shape}")
    print(f"Output shape: {output.shape}")
    print("Transformer Encoder test successful!")
