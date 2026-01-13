import sys
import os

# Get the parent directory (main project directory)
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

# Get the transformer directory
transformer_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, transformer_dir)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Import from parent directory
sys.path.insert(0, parent_dir)
from dataset import TranslationDataset
from model import Transformer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
print(f"Using device: {DEVICE}\n")

def train_transformer():
    # Load dataset
    print("Loading dataset...")
    train_dataset = TranslationDataset(
        "data/processed/train.csv",
        "data/processed/vocab_en.json",
        "data/processed/vocab_fr.json"
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    vocab_en_size = len(train_dataset.vocab_en)
    vocab_fr_size = len(train_dataset.vocab_fr)
    
    print(f"English vocab size: {vocab_en_size}")
    print(f"French vocab size: {vocab_fr_size}")

    model = Transformer(vocab_en_size, vocab_fr_size).to(DEVICE)

    pad_idx = train_dataset.pad_idx_en
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    N_EPOCHS = 10

    model.train()

    for epoch in tqdm(range(N_EPOCHS), desc="Epochs", unit="epoch"):
        epoch_loss = 0
        
        # Progress bar for batches
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{N_EPOCHS}", leave=False)

        for src, tgt_input, tgt_output in progress_bar:
            src = src.to(DEVICE)
            tgt_input = tgt_input.to(DEVICE)
            tgt_output = tgt_output.to(DEVICE)

            optimizer.zero_grad()

            output = model(src, tgt_input, src_pad_idx=pad_idx, tgt_pad_idx=pad_idx)

            loss = criterion(
                output.reshape(-1, vocab_fr_size),
                tgt_output.reshape(-1)
            )

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            
            # Update progress bar with current loss
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{N_EPOCHS} | Average Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), "transformer_model.pt")
    print("Transformer training completed and model saved.")


if __name__ == "__main__":
    train_transformer()