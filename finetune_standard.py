"""
Standard finetuning script for nanoGPT (no JEPA loss).

Uses the same paraphrase pair data as JEPA finetuning, but only trains
with standard next-token prediction loss. This is Model B for comparison.
"""

import os
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import tiktoken

from model import GPT, GPTConfig

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

# Paths
PRETRAINED_MODEL = "out/best_model.pt"
PAIRS_FILE = "data/jepa_pairs.jsonl"
OUTPUT_MODEL = "out/standard_model.pt"

# Training (match JEPA finetuning settings)
batch_size = 16
num_epochs = 4
learning_rate = 2e-5
weight_decay = 0.1
grad_clip = 1.0
max_seq_len = 256

# Logging
log_interval = 10

# Device
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------

class StandardFinetuneDataset(Dataset):
    """
    Dataset that uses both views from JEPA pairs for standard LM training.
    This ensures we train on the same data as JEPA finetuning.
    """

    def __init__(self, pairs_file: str, max_len: int = 256):
        self.samples = []
        self.enc = tiktoken.get_encoding("gpt2")
        self.max_len = max_len

        # Load pairs and use both views as separate training examples
        with open(pairs_file, "r") as f:
            for line in f:
                pair = json.loads(line)
                self.samples.append(pair["view1"])
                self.samples.append(pair["view2"])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tokens = self.enc.encode_ordinary(self.samples[idx])[:self.max_len]
        return torch.tensor(tokens, dtype=torch.long)


def collate_fn(batch):
    """Pad sequences to same length within batch."""
    padded = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=0)
    return padded


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

def train():
    print("=" * 60)
    print("Standard Finetuning (No JEPA)")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Learning rate: {learning_rate}")
    print(f"Epochs: {num_epochs}")
    print("=" * 60)

    # Load pretrained model
    print(f"\nLoading pretrained model from {PRETRAINED_MODEL}...")
    checkpoint = torch.load(PRETRAINED_MODEL, map_location=device, weights_only=False)
    config = checkpoint["config"]
    print(f"Model: {config.n_layer} layers, {config.n_head} heads, {config.n_embd} embed dim")

    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model"])
    print(f"Loaded checkpoint from iter {checkpoint.get('iter_num', 'unknown')}")
    print(f"Pretrained val loss: {checkpoint.get('val_loss', 'unknown'):.4f}")

    # Load dataset
    print(f"\nLoading data from {PAIRS_FILE}...")
    dataset = StandardFinetuneDataset(PAIRS_FILE, max_len=max_seq_len)
    print(f"Total samples: {len(dataset)} (2x pairs, using both views)")

    # Split into train/val
    val_size = int(len(dataset) * 0.1)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Training loop
    print("\n" + "=" * 60)
    print("Starting standard finetuning...")
    print("=" * 60)
    print(f"{'Step':>6} | {'Loss':>8} | {'Time':>8}")
    print("-" * 35)

    os.makedirs("out", exist_ok=True)
    best_val_loss = float("inf")
    global_step = 0
    start_time = time.time()

    for epoch in range(num_epochs):
        model.train()
        epoch_losses = []

        for batch_idx, tokens in enumerate(train_loader):
            tokens = tokens.to(device)

            # Forward pass
            logits, _ = model(tokens)

            # Next-token prediction loss
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = tokens[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=0
            )

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            epoch_losses.append(loss.item())

            # Logging
            if global_step % log_interval == 0:
                elapsed = time.time() - start_time
                mins, secs = divmod(int(elapsed), 60)
                print(f"{global_step:>6} | {loss.item():>8.4f} | {mins:02d}:{secs:02d}")

            global_step += 1

        # End of epoch
        print("-" * 35)
        print(f">>> Epoch {epoch + 1}/{num_epochs} complete")
        print(f"    Avg train loss: {np.mean(epoch_losses):.4f}")

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for tokens in val_loader:
                tokens = tokens.to(device)
                logits, _ = model(tokens)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = tokens[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=0
                )
                val_losses.append(loss.item())

        val_loss = np.mean(val_losses)
        print(f"    Val loss: {val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model": model.state_dict(),
                "config": config,
                "epoch": epoch + 1,
                "val_loss": best_val_loss,
            }, OUTPUT_MODEL)
            print(f"    >>> New best model saved! (val_loss={best_val_loss:.4f})")

        print("-" * 35)

    # Final summary
    total_time = time.time() - start_time
    mins, secs = divmod(int(total_time), 60)

    print("\n" + "=" * 60)
    print("Standard finetuning complete!")
    print(f"Total time: {mins}m {secs}s")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {OUTPUT_MODEL}")
    print("=" * 60)

    # Generate sample
    print("\n--- Sample generation ---")
    generate_sample(model)


def generate_sample(model):
    """Generate a sample from the finetuned model."""
    model.eval()
    enc = tiktoken.get_encoding("gpt2")

    prompt = "Once upon a time"
    print(f"Prompt: {prompt}")
    print("-" * 40)

    start_ids = enc.encode(prompt)
    x = torch.tensor([start_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        y = model.generate(x, max_new_tokens=150, temperature=0.8, top_k=40)

    print(enc.decode(y[0].tolist()))


if __name__ == "__main__":
    train()
