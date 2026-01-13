import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import json
import ast
import math
from dataset import TranslationDataset
from encoder import Encoder
from decoder import Decoder
from model import Seq2Seq
from config import SPECIAL_TOKENS, MAX_LEN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_vocab(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def invert_vocab(vocab):
    return {int(v): k for k, v in vocab.items()}

def greedy_translate(model, src_tensor, vocab_fr, inv_vocab_fr, max_len):
    model.eval()

    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(src_tensor)

        input_token = torch.tensor(
            [vocab_fr[SPECIAL_TOKENS["sos"]]],
            device=DEVICE
        )

        translated_tokens = []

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

def beam_search_translate(
    model,
    src_tensor,
    vocab_fr,
    inv_vocab_fr,
    max_len,
    beam_width=3
):
    model.eval()

    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(src_tensor)

        # Each beam: (tokens, log_prob, hidden, cell)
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
    # Load dataset (test set)
    test_dataset = TranslationDataset(
        "data/processed/test.csv",
        "data/processed/vocab_en.json",
        "data/processed/vocab_fr.json"
    )

    vocab_en = test_dataset.vocab_en
    vocab_fr = test_dataset.vocab_fr
    inv_vocab_fr = invert_vocab(vocab_fr)

    # Load model
    encoder = Encoder(len(vocab_en)).to(DEVICE)
    decoder = Decoder(len(vocab_fr)).to(DEVICE)
    model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

    model.load_state_dict(torch.load("seq2seq_model.pt", map_location=DEVICE))
    model.eval()

    print("\n=== SAMPLE TRANSLATIONS ===\n")

    for i in range(5):
        src, _, _ = test_dataset[i]
        src = src.unsqueeze(0).to(DEVICE)

        en_tokens = test_dataset.en_tokens.iloc[i]
        en_sentence = " ".join(en_tokens)

        greedy = greedy_translate(
            model, src, vocab_fr, inv_vocab_fr, MAX_LEN
        )

        beam = beam_search_translate(
            model, src, vocab_fr, inv_vocab_fr, MAX_LEN, beam_width=3
        )

        print(f"EN: {en_sentence}")
        print(f"FR (greedy): {' '.join(greedy)}")
        print(f"FR (beam):   {' '.join(beam)}")
        print("-" * 60)

if __name__ == "__main__":
    main()