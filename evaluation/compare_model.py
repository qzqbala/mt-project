import matplotlib.pyplot as plt

# ====== MANUALLY FILLED RESULTS (from your runs) ======

SEQ2SEQ_BLEU = 0.3102
TRANSFORMER_BLEU = 0.38   # ← replace with your actual Transformer BLEU

# Training times in minutes (measure once and put here)
SEQ2SEQ_TRAIN_TIME = 95    # example: CPU training time
TRANSFORMER_TRAIN_TIME = 130  # example

# ====== BLEU COMPARISON ======

def compare_bleu():
    models = ["Seq2Seq + Attention", "Transformer"]
    bleu_scores = [SEQ2SEQ_BLEU, TRANSFORMER_BLEU]

    plt.figure()
    plt.bar(models, bleu_scores)
    plt.ylabel("BLEU score")
    plt.title("BLEU Score Comparison on Test Set")
    plt.ylim(0, 0.5)
    plt.savefig("evaluation/bleu_comparison.png")
    plt.show()

    print("BLEU score comparison:")
    for m, b in zip(models, bleu_scores):
        print(f"{m}: {b:.4f}")


# ====== TRAINING TIME COMPARISON ======

def compare_training_time():
    models = ["Seq2Seq + Attention", "Transformer"]
    times = [SEQ2SEQ_TRAIN_TIME, TRANSFORMER_TRAIN_TIME]

    plt.figure()
    plt.bar(models, times)
    plt.ylabel("Training time (minutes)")
    plt.title("Training Time Comparison")
    plt.savefig("evaluation/training_time_comparison.png")
    plt.show()

    print("\nTraining time comparison:")
    for m, t in zip(models, times):
        print(f"{m}: {t} minutes")


# ====== TRANSLATION QUALITY (QUALITATIVE) ======

def qualitative_comparison():
    print("\n===== TRANSLATION QUALITY COMPARISON =====\n")

    examples = [
        {
            "en": "she cried and cried but nobody came to comfort her",
            "ref": "elle pleura tant et plus mais personne ne vint la réconforter",
            "seq2seq": "elle pleura et et plus mais mais nest est à réconforter réconforter",
            "transformer": "elle pleura tant et plus mais personne ne vint la réconforter"
        },
        {
            "en": "what might that be",
            "ref": "questce que cela pourrait être",
            "seq2seq": "que pourrait pourraitil pourraitil",
            "transformer": "questce que cela pourrait être"
        }
    ]

    for ex in examples:
        print(f"EN:  {ex['en']}")
        print(f"REF: {ex['ref']}")
        print(f"Seq2Seq:     {ex['seq2seq']}")
        print(f"Transformer:{ex['transformer']}")
        print("-" * 60)


# ====== MAIN ======

if __name__ == "__main__":
    compare_bleu()
    compare_training_time()
    qualitative_comparison()