import torch
import torch.nn as nn
import torch.nn.functional as F

class BahdanauAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()

        self.W_enc = nn.Linear(hidden_size, hidden_size)
        self.W_dec = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs):
        """
        decoder_hidden: [1, batch, hidden]
        encoder_outputs: [batch, src_len, hidden]
        """

        batch_size, src_len, hidden_size = encoder_outputs.size()

        # Repeat decoder hidden across time steps
        decoder_hidden = decoder_hidden.permute(1, 0, 2)   # [batch, 1, hidden]
        decoder_hidden = decoder_hidden.repeat(1, src_len, 1)

        # Alignment scores
        energy = torch.tanh(
            self.W_enc(encoder_outputs) +
            self.W_dec(decoder_hidden)
        )

        scores = self.v(energy).squeeze(2)   # [batch, src_len]

        # Attention weights
        attn_weights = F.softmax(scores, dim=1)

        # Context vector
        context = torch.bmm(
            attn_weights.unsqueeze(1),
            encoder_outputs
        ).squeeze(1)   # [batch, hidden]

        return context, attn_weights
if __name__ == "__main__":
    # Test attention mechanism
    batch_size = 32
    src_len = 17
    hidden_size = 512
    
    attention = BahdanauAttention(hidden_size)
    
    # Create dummy inputs
    decoder_hidden = torch.randn(1, batch_size, hidden_size)
    encoder_outputs = torch.randn(batch_size, src_len, hidden_size)
    
    # Forward pass
    context, attn_weights = attention(decoder_hidden, encoder_outputs)
    
    print("Attention mechanism test successful!")
    print(f"Decoder hidden shape: {decoder_hidden.shape}")
    print(f"Encoder outputs shape: {encoder_outputs.shape}")
    print(f"Context vector shape: {context.shape}")
    print(f"Attention weights shape: {attn_weights.shape}")
    print(f"Attention weights sum (should be ~1.0): {attn_weights[0].sum().item():.4f}")