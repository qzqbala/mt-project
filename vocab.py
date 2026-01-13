import json
import ast
import os
from pathlib import Path
from collections import Counter
import pandas as pd
from config import SPECIAL_TOKENS, MAX_LEN

def build_vocab(sentences, min_freq=2):
    """Build vocabulary from sentences with special tokens."""
    counter = Counter()
    for tokens in sentences:
        if isinstance(tokens, list):
            counter.update(tokens)
    
    vocab = {
        SPECIAL_TOKENS["pad"]: 0,
        SPECIAL_TOKENS["sos"]: 1,
        SPECIAL_TOKENS["eos"]: 2,
        SPECIAL_TOKENS["unk"]: 3,
    }

    idx = 4
    for word, freq in sorted(counter.items(), key=lambda x: x[1], reverse=True):
        if freq >= min_freq:
            vocab[word] = idx
            idx += 1

    return vocab

def save_vocab(vocab, path):
    """Save vocabulary to JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print(f"Vocabulary saved to {path}")

def load_vocab(path):
    """Load vocabulary from JSON file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Vocabulary file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def encode_sentence(tokens, vocab):
    """Encode tokens to indices using vocabulary."""
    encoded = [vocab[SPECIAL_TOKENS["sos"]]]
    for token in tokens:
        encoded.append(vocab.get(token, vocab[SPECIAL_TOKENS["unk"]]))
    encoded.append(vocab[SPECIAL_TOKENS["eos"]])
    return encoded

def pad_sequence(seq, max_len, pad_idx):
    """Pad or truncate sequence to fixed length."""
    if len(seq) < max_len:
        seq = seq + [pad_idx] * (max_len - len(seq))
    else:
        seq = seq[:max_len]
    return seq

def parse_tokens(token_str):
    """Safely parse token strings."""
    if isinstance(token_str, list):
        return token_str
    if isinstance(token_str, str):
        try:
            return ast.literal_eval(token_str)
        except (ValueError, SyntaxError):
            return []
    return []

def main():
    """Main function to build and save vocabularies."""
    data_path = Path("data/processed/train.csv")
    
    if not data_path.exists():
        raise FileNotFoundError(f"Training data not found: {data_path}")
    
    print(f"Loading data from {data_path}...")
    train_df = pd.read_csv(data_path)

    en_tokens = train_df["en_tokens"].apply(parse_tokens)
    fr_tokens = train_df["fr_tokens"].apply(parse_tokens)
    print("Building vocabularies...")
    
    en_vocab = build_vocab(en_tokens, min_freq=2)
    fr_vocab = build_vocab(fr_tokens, min_freq=2)
    save_vocab(en_vocab, "data/processed/vocab_en.json")
    save_vocab(fr_vocab, "data/processed/vocab_fr.json")

    print(f"\nVocabulary Statistics:")
    print(f"English vocab size: {len(en_vocab)}")
    print(f"French vocab size: {len(fr_vocab)}")
    
    return en_vocab, fr_vocab

if __name__ == "__main__":
    main()
