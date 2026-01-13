import torch
import torch.nn as nn
import random
from encoder import Encoder
from decoder import Decoder

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, tgt_input, teacher_forcing_ratio=0.5):
        """
        src: [batch, src_len]
        tgt_input: [batch, tgt_len]
        """

        batch_size = src.size(0)
        tgt_len = tgt_input.size(1)
        vocab_size = self.decoder.fc.out_features

        outputs = torch.zeros(batch_size, tgt_len, vocab_size).to(self.device)

        encoder_outputs, hidden, cell = self.encoder(src)

        # first decoder input = <sos>
        input_token = tgt_input[:, 0]

        for t in range(tgt_len):
            output, hidden, cell, _ = self.decoder(
                input_token, hidden, cell, encoder_outputs
            )

            outputs[:, t, :] = output

            # forcing
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)

            input_token = tgt_input[:, t] if teacher_force else top1

        return outputs

if __name__ == "__main__":
    # Test Seq2Seq model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    batch_size = 32
    src_len = 17
    tgt_len = 16
    en_vocab_size = 8907
    fr_vocab_size = 15723
    embed_size = 256
    hidden_size = 512
    
    # Create encoder and decoder
    encoder = Encoder(en_vocab_size, embed_size, hidden_size)
    decoder = Decoder(fr_vocab_size, embed_size, hidden_size)
    
    # Create model
    model = Seq2Seq(encoder, decoder, device)
    model = model.to(device)
    
    # Create dummy data
    src = torch.randint(0, en_vocab_size, (batch_size, src_len)).to(device)
    tgt_input = torch.randint(0, fr_vocab_size, (batch_size, tgt_len)).to(device)
    
    # Forward pass
    outputs = model(src, tgt_input, teacher_forcing_ratio=0.5)
    
    print("Seq2Seq model test successful!")
    print(f"Source shape: {src.shape}")
    print(f"Target input shape: {tgt_input.shape}")
    print(f"Output shape: {outputs.shape}")
    print(f"Device: {device}")