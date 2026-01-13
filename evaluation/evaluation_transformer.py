import sys
import os

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

# Add transformer directory to path
transformer_dir = os.path.join(parent_dir, 'transformer')
sys.path.insert(0, transformer_dir)

import torch
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from tqdm import tqdm

from dataset import TranslationDataset
from transformer.model import Transformer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "transformer_model.pt"


def greedy_translate_transformer(model, src_tensor, vocab_fr, inv_vocab_fr, max_len, eos_idx):
    """Greedy decoding for transformer"""
    model.eval()
    src = src_tensor.unsqueeze(0).to(DEVICE)
    
    # Start with SOS token (assuming it's at index 1 like in our vocab)
    tgt = torch.tensor([[1]], device=DEVICE, dtype=torch.long)

    with torch.no_grad():
        for _ in range(max_len - 1):
            output = model(src, tgt, src_pad_idx=0, tgt_pad_idx=0)
            next_token = output[:, -1, :].argmax(dim=-1).item()

            if next_token == eos_idx:
                break

            tgt = torch.cat(
                [tgt, torch.tensor([[next_token]], device=DEVICE, dtype=torch.long)], dim=1
            )

    # Convert to tokens, skip SOS and EOS
    result = []
    for token_id in tgt.squeeze(0).tolist()[1:]:
        if token_id == eos_idx or token_id in [0, 1]:  # Skip pad, sos, eos
            continue
        if token_id in inv_vocab_fr:
            result.append(inv_vocab_fr[token_id])
    return result


def invert_vocab(vocab):
    return {int(v): k for k, v in vocab.items()}


def main():
    print("Loading test dataset...")
    test_dataset = TranslationDataset(
        "data/processed/test.csv",
        "data/processed/vocab_en.json",
        "data/processed/vocab_fr.json"
    )
    
    vocab_en = test_dataset.vocab_en
    vocab_fr = test_dataset.vocab_fr
    inv_vocab_fr = invert_vocab(vocab_fr)
    
    eos_idx = vocab_fr.get('<eos>', 2)

    print("Loading Transformer model...")
    model = Transformer(len(vocab_en), len(vocab_fr)).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    references = []
    hypotheses = []

    print("\nGenerating translations for BLEU evaluation...")

    for i in tqdm(range(len(test_dataset)), desc="Samples"):
        src, _, _ = test_dataset[i]
        
        # Get reference translation
        ref_tokens = test_dataset.fr_tokens.iloc[i]
        references.append([ref_tokens])

        # Generate prediction
        pred_tokens = greedy_translate_transformer(
            model, src, vocab_fr, inv_vocab_fr, test_dataset.max_len, eos_idx
        )

        hypotheses.append(pred_tokens)

    smoothing = SmoothingFunction().method4
    bleu = corpus_bleu(
        references, hypotheses, smoothing_function=smoothing
    )

    print("\n===== BLEU EVALUATION (Transformer, Greedy) =====")
    print(f"Corpus BLEU score: {bleu:.4f}")
    
    print("\n=== SAMPLE TRANSLATIONS ===\n")
    
    for i in range(min(5, len(test_dataset))):
        src, _, _ = test_dataset[i]
        en_sentence = " ".join(test_dataset.en_tokens.iloc[i])
        ref_sentence = " ".join(test_dataset.fr_tokens.iloc[i])
        
        pred_tokens = greedy_translate_transformer(
            model, src, vocab_fr, inv_vocab_fr, test_dataset.max_len, eos_idx
        )
        
        print(f"EN:  {en_sentence}")
        print(f"REF: {ref_sentence}")
        print(f"PRED: {' '.join(pred_tokens)}")
        print("-" * 60)



if __name__ == "__main__":
    main()