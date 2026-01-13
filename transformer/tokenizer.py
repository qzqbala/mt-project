import sentencepiece as spm
import os

DATA_DIR = "data/processed"
MODEL_PREFIX = "bpe_en_fr"
VOCAB_SIZE = 8000

def train_bpe():
    # Prepare training text
    input_file = os.path.join(DATA_DIR, "bpe_train.txt")

    with open(input_file, "w", encoding="utf-8") as f:
        for split in ["train.csv"]:
            path = os.path.join(DATA_DIR, split)
            with open(path, encoding="utf-8") as csvfile:
                for line in csvfile.readlines()[1:]:
                    parts = line.split(",")
                    if len(parts) >= 2:
                        f.write(parts[0].strip() + "\n")
                        f.write(parts[1].strip() + "\n")

    # Train BPE model
    spm.SentencePieceTrainer.train(
        input=input_file,
        model_prefix=MODEL_PREFIX,
        vocab_size=VOCAB_SIZE,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3
    )

    print("BPE tokenizer trained successfully.")

if __name__ == "__main__":
    train_bpe()