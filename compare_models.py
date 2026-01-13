"""
Compare base model vs standard finetuned vs JEPA-finetuned model.

Run with: uv run python compare_models.py
"""

import os
import torch
import tiktoken
from model import GPT

# Paths
BASE_MODEL = "out/best_model.pt"
STANDARD_MODEL = "out/standard_model.pt"
JEPA_MODEL = "out/jepa_model.pt"

# Device
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

# Test prompts
PROMPTS = [
    "Once upon a time",
    "There was a little girl named",
    "One day, a boy found a",
    "Tell me a story",
    "The end.",
    "The big bad wolf",
    "Tell me your favorite story"
]


def load_model(path):
    """Load a model from checkpoint."""
    if not os.path.exists(path):
        return None
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def generate(model, prompt, enc, max_tokens=100):
    """Generate text from a prompt."""
    tokens = enc.encode(prompt)
    x = torch.tensor([tokens], dtype=torch.long, device=device)
    with torch.no_grad():
        y = model.generate(x, max_new_tokens=max_tokens, temperature=0.8, top_k=40)
    return enc.decode(y[0].tolist())


def main():
    enc = tiktoken.get_encoding("gpt2")

    print("=" * 70)
    print("Model Comparison: Base vs Standard vs JEPA")
    print("=" * 70)

    # Load models
    print(f"\nLoading base model from {BASE_MODEL}...")
    base_model = load_model(BASE_MODEL)
    if base_model is None:
        print("  ERROR: Base model not found!")
        return

    print(f"Loading standard finetuned model from {STANDARD_MODEL}...")
    standard_model = load_model(STANDARD_MODEL)
    if standard_model is None:
        print("  Standard model not found - run finetune_standard.py first")

    print(f"Loading JEPA model from {JEPA_MODEL}...")
    jepa_model = load_model(JEPA_MODEL)
    if jepa_model is None:
        print("  JEPA model not found - run finetune_jepa.py first")

    print()

    # Generate from each prompt
    for i, prompt in enumerate(PROMPTS):
        print("=" * 70)
        print(f"PROMPT {i+1}: \"{prompt}\"")
        print("=" * 70)

        print("\n[BASE MODEL]")
        print("-" * 40)
        print(generate(base_model, prompt, enc))

        if standard_model:
            print("\n[STANDARD FINETUNED]")
            print("-" * 40)
            print(generate(standard_model, prompt, enc))

        if jepa_model:
            print("\n[JEPA FINETUNED]")
            print("-" * 40)
            print(generate(jepa_model, prompt, enc))

        print()

    print("=" * 70)
    print("Done!")
    print("=" * 70)


if __name__ == "__main__":
    main()
