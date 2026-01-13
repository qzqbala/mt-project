import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Add seq2seq directory to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'seq2seq'))

import torch
import json
import ast
import matplotlib.pyplot as plt
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

from dataset import TranslationDataset
from encoder import Encoder
from decoder import Decoder
from model import Seq2Seq
from config import SPECIAL_TOKENS, MAX_LEN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def invert_vocab(vocab):
    return {int(v): k for k, v in vocab.items()}


def greedy_translate(model, src_tensor, vocab_fr, inv_vocab_fr, max_len):
    model.eval()
    translated_tokens = []

    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(src_tensor)

        input_token = torch.tensor(
            [vocab_fr[SPECIAL_TOKENS["sos"]]],
            device=DEVICE
        )

        for _ in range(max_len):
            output, hidden, cell, _ = model.decoder(
                input_token, hidden, cell, encoder_outputs
            )

            top1 = output.argmax(1).item()

            if top1 == vocab_fr[SPECIAL_TOKENS["eos"]]:
                break

            translated_tokens.append(inv_vocab_fr[top1])
            input_token = torch.tensor([top1], device=DEVICE)

    return translated_tokens


def beam_search_translate(model, src_tensor, vocab_fr, inv_vocab_fr, max_len, beam_width=3):
    """Beam search translation"""
    model.eval()

    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(src_tensor)

        beams = [
            (
                [vocab_fr[SPECIAL_TOKENS["sos"]]],
                0.0,
                hidden,
                cell
            )
        ]

        completed_beams = []

        for _ in range(max_len):
            new_beams = []

            for tokens, log_prob, h, c in beams:
                last_token = tokens[-1]

                if last_token == vocab_fr[SPECIAL_TOKENS["eos"]]:
                    completed_beams.append((tokens, log_prob))
                    continue

                input_token = torch.tensor([last_token], device=DEVICE)

                output, h_new, c_new, _ = model.decoder(
                    input_token, h, c, encoder_outputs
                )

                log_probs = torch.log_softmax(output, dim=1)
                topk_log_probs, topk_indices = torch.topk(
                    log_probs, beam_width
                )

                for i in range(beam_width):
                    next_token = topk_indices[0, i].item()
                    next_log_prob = log_prob + topk_log_probs[0, i].item()

                    new_beams.append(
                        (
                            tokens + [next_token],
                            next_log_prob,
                            h_new,
                            c_new
                        )
                    )

            beams = sorted(
                new_beams,
                key=lambda x: x[1],
                reverse=True
            )[:beam_width]

            if not beams:
                break

        completed_beams.extend([(t, s) for t, s, _, _ in beams])

        if not completed_beams:
            return []

        best_tokens = max(completed_beams, key=lambda x: x[1])[0]

    result = []
    for token in best_tokens:
        if token in (
            vocab_fr[SPECIAL_TOKENS["sos"]],
            vocab_fr[SPECIAL_TOKENS["eos"]]
        ):
            continue
        result.append(inv_vocab_fr[token])

    return result


def main():
    print("Loading test dataset...")
    test_dataset = TranslationDataset(
        "data/processed/test.csv",
        "data/processed/vocab_en.json",
        "data/processed/vocab_fr.json"
    )

    vocab_fr = test_dataset.vocab_fr
    inv_vocab_fr = invert_vocab(vocab_fr)

    # Load model
    encoder = Encoder(len(test_dataset.vocab_en)).to(DEVICE)
    decoder = Decoder(len(vocab_fr)).to(DEVICE)
    model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

    model.load_state_dict(torch.load("seq2seq_model.pt", map_location=DEVICE))
    model.eval()

    references = []
    hypotheses = []

    print("Generating translations for BLEU...")

    for i in range(len(test_dataset)):
        src, _, _ = test_dataset[i]
        src = src.unsqueeze(0).to(DEVICE)

        # Ground truth French tokens
        ref_tokens = test_dataset.fr_tokens.iloc[i]
        references.append([ref_tokens])

        # Prediction
        pred_tokens = greedy_translate(
            model,
            src,
            vocab_fr,
            inv_vocab_fr,
            MAX_LEN
        )

        hypotheses.append(pred_tokens)

        if (i + 1) % 1000 == 0:
            print(f"Processed {i + 1}/{len(test_dataset)} samples")

    # BLEU score
    smoothing = SmoothingFunction().method4
    bleu_score = corpus_bleu(
        references,
        hypotheses,
        smoothing_function=smoothing
    )

    print("\n===== BLEU EVALUATION (Seq2Seq + Attention, Greedy) =====")
    print(f"Corpus BLEU score: {bleu_score:.4f}")
    print("\n=== SAMPLE TRANSLATIONS ===\n")

    for i in range(min(5, len(test_dataset))):
        src, _, _ = test_dataset[i]
        src = src.unsqueeze(0).to(DEVICE)

        en_sentence = " ".join(test_dataset.en_tokens.iloc[i])
        ref_sentence = " ".join(test_dataset.fr_tokens.iloc[i])

        greedy = greedy_translate(
            model, src, vocab_fr, inv_vocab_fr, MAX_LEN
        )

        beam = beam_search_translate(
            model, src, vocab_fr, inv_vocab_fr, MAX_LEN, beam_width=3
        )

        print(f"EN:  {en_sentence}")
        print(f"REF: {ref_sentence}")
        print(f"FR (greedy): {' '.join(greedy)}")
        print(f"FR (beam):   {' '.join(beam)}")
        print("-" * 60)

    print("\n===== COMMON ERRORS (QUALITATIVE OBSERVATION) =====")
    print("- Token repetition (e.g., 'et et', 'mais mais')")
    print("- Pronoun and agreement errors (e.g., 'vous te')")
    print("- Morphological inconsistencies")
    print("- Limited fluency due to greedy decoding")
    
    # Create output directory if it doesn't exist
    os.makedirs("evaluation", exist_ok=True)
    
    plt.figure(figsize=(8, 5))
    plt.bar(["Seq2Seq (Greedy)"], [bleu_score])
    plt.ylabel("BLEU score")
    plt.title("BLEU Score on Test Set")
    plt.ylim(0, 1)
    plt.savefig("evaluation/bleu_seq2seq.png")
    print(f"\nBLEU score plot saved to evaluation/bleu_seq2seq.png")
    plt.close()


if __name__ == "__main__":
    main()