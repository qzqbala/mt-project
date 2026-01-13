import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_size=256, hidden_size=512, num_layers=1):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(
            embed_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

    def forward(self, src):
        """
        src: [batch_size, seq_len]
        """
        embedded = self.embedding(src)              # [batch, seq, embed]
        outputs, (hidden, cell) = self.lstm(embedded)

        # outputs: all hidden states (for attention)
        # hidden: last hidden state
        return outputs, hidden, cell

if __name__ == "__main__":
    # Test the encoder
    batch_size = 32
    seq_len = 17
    vocab_size = 8907
    embed_size = 256
    hidden_size = 512
    
    encoder = Encoder(vocab_size, embed_size, hidden_size)
    
    # Create dummy input
    src = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    # Forward pass
    outputs, hidden, cell = encoder(src)
    
    print("Encoder test successful!")
    print(f"Input shape: {src.shape}")
    print(f"Outputs shape: {outputs.shape}")
    print(f"Hidden state shape: {hidden.shape}")
    print(f"Cell state shape: {cell.shape}")