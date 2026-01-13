import json
import ast
import os
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from vocab import encode_sentence, pad_sequence, parse_tokens
from config import MAX_LEN, SPECIAL_TOKENS

class TranslationDataset(Dataset):
    def __init__(self, csv_path, vocab_en_path, vocab_fr_path):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        if not os.path.exists(vocab_en_path):
            raise FileNotFoundError(f"English vocab file not found: {vocab_en_path}")
        if not os.path.exists(vocab_fr_path):
            raise FileNotFoundError(f"French vocab file not found: {vocab_fr_path}")
        
        self.df = pd.read_csv(csv_path)

        with open(vocab_en_path, "r", encoding="utf-8") as f:
            self.vocab_en = json.load(f)
        with open(vocab_fr_path, "r", encoding="utf-8") as f:
            self.vocab_fr = json.load(f)
        
        # Parse tokens safely
        self.en_tokens = self.df["en_tokens"].apply(parse_tokens)
        self.fr_tokens = self.df["fr_tokens"].apply(parse_tokens)

        self.pad_idx_en = self.vocab_en[SPECIAL_TOKENS["pad"]]
        self.pad_idx_fr = self.vocab_fr[SPECIAL_TOKENS["pad"]]

        # +2 because <sos> and <eos>
        self.max_len = MAX_LEN + 2

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        en_tokens = self.en_tokens.iloc[idx]
        fr_tokens = self.fr_tokens.iloc[idx]

        # Encode
        src = encode_sentence(en_tokens, self.vocab_en)
        tgt = encode_sentence(fr_tokens, self.vocab_fr)

        # Pad
        src = pad_sequence(src, self.max_len, self.pad_idx_en)
        tgt = pad_sequence(tgt, self.max_len, self.pad_idx_fr)

        src = torch.tensor(src, dtype=torch.long)

        tgt_input = torch.tensor(tgt[:-1], dtype=torch.long)
        tgt_output = torch.tensor(tgt[1:], dtype=torch.long)

        return src, tgt_input, tgt_output

if __name__ == "__main__":
    print("Creating translation dataset...")
    
    dataset = TranslationDataset(
        "data/processed/train.csv",
        "data/processed/vocab_en.json",
        "data/processed/vocab_fr.json"
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Test with a sample
    src, tgt_input, tgt_output = dataset[0]
    print(f"Source shape: {src.shape}")
    print(f"Target input shape: {tgt_input.shape}")
    print(f"Target output shape: {tgt_output.shape}")
    
    # Create DataLoader
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    print(f"DataLoader batches: {len(dataloader)}")
    
    # Test a batch
    batch = next(iter(dataloader))
    src_batch, tgt_input_batch, tgt_output_batch = batch
    print(f"\nBatch shapes:")
    print(f"  Source: {src_batch.shape}")
    print(f"  Target input: {tgt_input_batch.shape}")
    print(f"  Target output: {tgt_output_batch.shape}")
    print("\nDataset created successfully!")