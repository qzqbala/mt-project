import pandas as pd
import re
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from config import DATA_PATH, MAX_LEN, TRAIN_RATIO, VAL_RATIO, TEST_RATIO

def clean_sentence(sentence):
    if pd.isna(sentence):
        return ""
    sentence = str(sentence).lower()
    sentence = re.sub(r"[^a-zàâçéèêëîïôûùüÿñæœ\s]", "", sentence)
    sentence = re.sub(r"\s+", " ", sentence).strip()
    return sentence

def tokenize(sentence):
    if not sentence:
        return []
    return sentence.split()

def load_and_clean_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    
    df = pd.read_csv(path, encoding='utf-8')
    
    if len(df.columns) < 2:
        raise ValueError(f"Expected at least 2 columns, got {len(df.columns)}")

    df.columns = ["en", "fr"]
    df.dropna(inplace=True)

    df["en"] = df["en"].apply(clean_sentence)
    df["fr"] = df["fr"].apply(clean_sentence)

    df["en_tokens"] = df["en"].apply(tokenize)
    df["fr_tokens"] = df["fr"].apply(tokenize)

    df = df[
        (df["en_tokens"].apply(len) > 0) &
        (df["fr_tokens"].apply(len) > 0) &
        (df["en_tokens"].apply(len) <= MAX_LEN) &
        (df["fr_tokens"].apply(len) <= MAX_LEN)
    ]

    return df

def split_dataset(df):
    train_df, temp_df = train_test_split(
        df, train_size=TRAIN_RATIO, random_state=42
    )

    val_size = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df, train_size=val_size, random_state=42
    )

    return train_df, val_df, test_df

if __name__ == "__main__":
    # Create output directory if it doesn't exist
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading data from: {DATA_PATH}")
    df = load_and_clean_data(DATA_PATH)
    print(f"Loaded {len(df)} samples")
    
    print("Splitting dataset...")
    train_df, val_df, test_df = split_dataset(df)

    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    print("Preprocessing completed:")
    print(f"Train samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"Total samples: {len(train_df) + len(val_df) + len(test_df)}")