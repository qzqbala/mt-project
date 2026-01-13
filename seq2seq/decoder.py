import torch
import torch.nn as nn
import torch.nn.functional as F
from attention import BahdanauAttention

class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_size=256, hidden_size=512):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.attention = BahdanauAttention(hidden_size)

        self.lstm = nn.LSTM(
            embed_size + hidden_size,
            hidden_size,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_token, hidden, cell, encoder_outputs):
        """
        input_token: [batch]
        hidden: [1, batch, hidden]
        cell: [1, batch, hidden]
        encoder_outputs: [batch, src_len, hidden]
        """

        # Embed input token
        embedded = self.embedding(input_token).unsqueeze(1)
        # [batch, 1, embed]

        # Attention
        context, attn_weights = self.attention(hidden, encoder_outputs)
        context = context.unsqueeze(1)
        # [batch, 1, hidden]

        # Concatenate embedding + context
        lstm_input = torch.cat((embedded, context), dim=2)
        # [batch, 1, embed + hidden]

        # LSTM step
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        # output: [batch, 1, hidden]

        # Predict next word
        prediction = self.fc(output.squeeze(1))
        # [batch, vocab_size]

        return prediction, hidden, cell, attn_weights
if __name__ == "__main__":
    # Test decoder
    batch_size = 32
    src_len = 17
    vocab_size = 15723
    embed_size = 256
    hidden_size = 512
    
    decoder = Decoder(vocab_size, embed_size, hidden_size)
    
    # Create dummy inputs
    input_token = torch.randint(0, vocab_size, (batch_size,))
    hidden = torch.randn(1, batch_size, hidden_size)
    cell = torch.randn(1, batch_size, hidden_size)
    encoder_outputs = torch.randn(batch_size, src_len, hidden_size)
    
    # Forward pass
    prediction, hidden_new, cell_new, attn_weights = decoder(
        input_token, hidden, cell, encoder_outputs
    )
    
    print("Decoder test successful!")
    print(f"Input token shape: {input_token.shape}")
    print(f"Prediction shape: {prediction.shape}")
    print(f"Hidden state shape: {hidden_new.shape}")
    print(f"Cell state shape: {cell_new.shape}")
    print(f"Attention weights shape: {attn_weights.shape}")