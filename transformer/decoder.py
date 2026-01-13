import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from attention import MultiHeadAttention
from encoder import FeedForward, TransformerEncoder
from positional_encoding import PositionalEncoding


class DecoderLayer(nn.Module):
    def __init__(self, embed_size=512, heads=8, dropout=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(embed_size, heads)
        self.cross_attention = MultiHeadAttention(embed_size, heads)

        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.norm3 = nn.LayerNorm(embed_size)

        self.ffn = FeedForward(embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, tgt_mask=None, src_mask=None):

        attn1 = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn1))

        attn2 = self.cross_attention(x, enc_out, enc_out, src_mask)
        x = self.norm2(x + self.dropout(attn2))

        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_out))

        return x


class TransformerDecoder(nn.Module):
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
                DecoderLayer(embed_size, heads, dropout)
                for _ in range(num_layers)
            ]
        )

        self.fc_out = nn.Linear(embed_size, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, enc_out, tgt_mask=None, src_mask=None):
        x = self.embedding(tgt)
        x = self.positional_encoding(x)
        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x, enc_out, tgt_mask, src_mask)

        return self.fc_out(x)

if __name__ == "__main__":
    batch_size = 32
    src_len = 10
    tgt_len = 9
    vocab_size = 8000

    encoder = TransformerEncoder(vocab_size)
    decoder = TransformerDecoder(vocab_size)

    src = torch.randint(0, vocab_size, (batch_size, src_len))
    tgt = torch.randint(0, vocab_size, (batch_size, tgt_len))

    enc_out = encoder(src)
    out = decoder(tgt, enc_out)

    print(f"Source shape: {src.shape}")
    print(f"Target shape: {tgt.shape}")
    print(f"Encoder output shape: {enc_out.shape}")
    print(f"Decoder output shape: {out.shape}")
    print("Transformer Decoder test successful!")
