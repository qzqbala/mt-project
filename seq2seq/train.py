import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import TranslationDataset
from encoder import Encoder
from decoder import Decoder
from model import Seq2Seq
from config import SPECIAL_TOKENS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_seq2seq():
    print(f"Using device: {DEVICE}")
    
    train_dataset = TranslationDataset(
        "data/processed/train.csv",
        "data/processed/vocab_en.json",
        "data/processed/vocab_fr.json"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True
    )
    vocab_en_size = len(train_dataset.vocab_en)
    vocab_fr_size = len(train_dataset.vocab_fr)

    print(f"Encoder vocab size: {vocab_en_size}")
    print(f"Decoder vocab size: {vocab_fr_size}")

    encoder = Encoder(vocab_en_size).to(DEVICE)
    decoder = Decoder(vocab_fr_size).to(DEVICE)
    model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

    pad_idx = train_dataset.vocab_fr[SPECIAL_TOKENS["pad"]]
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    N_EPOCHS = 10

    model.train()

    for epoch in range(N_EPOCHS):
        epoch_loss = 0
        batch_count = 0

        for src, tgt_input, tgt_output in train_loader:
            src = src.to(DEVICE)
            tgt_input = tgt_input.to(DEVICE)
            tgt_output = tgt_output.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(src, tgt_input, teacher_forcing_ratio=0.5)
            # [batch, tgt_len, vocab]

            loss = criterion(
                outputs.view(-1, outputs.size(-1)),
                tgt_output.view(-1)
            )

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batch_count += 1
            
            if batch_count % 100 == 0:
                print(f"  Batch {batch_count}/{len(train_loader)} | Loss: {loss.item():.4f}")

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{N_EPOCHS} | Average Loss: {avg_loss:.4f}")

    print("Training completed!")
    
    # Save model
    torch.save(model.state_dict(), "seq2seq_model.pt")
    print("Model saved to seq2seq_model.pt")

if __name__ == "__main__":
    train_seq2seq()