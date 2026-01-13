import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from encoder import TransformerEncoder
from decoder import TransformerDecoder


class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        embed_size=512,
        num_layers=4,
        heads=8,
        dropout=0.1
    ):
        super().__init__()

        self.encoder = TransformerEncoder(
            src_vocab_size,
            embed_size,
            num_layers,
            heads,
            dropout
        )

        self.decoder = TransformerDecoder(
            tgt_vocab_size,
            embed_size,
            num_layers,
            heads,
            dropout
        )

    def make_src_mask(self, src, pad_idx):
        # [batch, src_len]
        return (src != pad_idx).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt, pad_idx):
        batch_size, tgt_len = tgt.shape

        pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)

        causal_mask = torch.tril(
            torch.ones((tgt_len, tgt_len), device=tgt.device)
        ).bool()

        return pad_mask & causal_mask

    def forward(self, src, tgt, src_pad_idx, tgt_pad_idx):
        src_mask = self.make_src_mask(src, src_pad_idx)
        tgt_mask = self.make_tgt_mask(tgt, tgt_pad_idx)

        enc_out = self.encoder(src, src_mask)
        out = self.decoder(tgt, enc_out, tgt_mask, src_mask)

        return out

if __name__ == "__main__":
    batch_size = 16
    src_len = 10
    tgt_len = 9
    vocab_size = 8000

    model = Transformer(vocab_size, vocab_size)

    src = torch.randint(0, vocab_size, (batch_size, src_len))
    tgt = torch.randint(0, vocab_size, (batch_size, tgt_len))

    out = model(src, tgt, src_pad_idx=0, tgt_pad_idx=0)
    
    print(f"Source shape: {src.shape}")
    print(f"Target shape: {tgt.shape}")
    print(f"Output shape: {out.shape}")
    print("Transformer model test successful!")
