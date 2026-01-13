"""
JEPA finetuning script for nanoGPT.

Implements the LLM-JEPA objective from the paper:
L_total = γ * L_LLM + λ * L_JEPA

where L_JEPA = 1 - cosine_similarity(Enc(view1), Enc(view2))
and Enc(x) = hidden state of the last token from the last layer.
"""

import os
import json
import time
import math
import random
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
OUTPUT_MODEL = "out/jepa_model.pt"

# JEPA hyperparameters (from paper)
LAMBDA_JEPA = 0.5         # Weight for JEPA loss
GAMMA_LLM = 1.0           # Weight for LLM loss

# Training
batch_size = 16           # Smaller batch for paired data
num_epochs = 4            # Match paper
learning_rate = 2e-5      # Lower LR for finetuning (from paper)
weight_decay = 0.1
grad_clip = 1.0
max_seq_len = 256         # Max tokens per view

# Logging
log_interval = 10
eval_interval = 100

# Device
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------

class JEPAPairDataset(Dataset):
    """Dataset of story-paraphrase pairs for JEPA training."""

    def __init__(self, pairs_file: str, max_len: int = 256):
        self.pairs = []
        with open(pairs_file, "r") as f:
            for line in f:
                self.pairs.append(json.loads(line))

        self.enc = tiktoken.get_encoding("gpt2")
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]

        # Tokenize both views
        view1_tokens = self.enc.encode_ordinary(pair["view1"])[:self.max_len]
        view2_tokens = self.enc.encode_ordinary(pair["view2"])[:self.max_len]

        return {
            "view1": torch.tensor(view1_tokens, dtype=torch.long),
            "view2": torch.tensor(view2_tokens, dtype=torch.long),
        }


def collate_fn(batch):
    """Pad sequences to same length within batch."""
    view1_list = [item["view1"] for item in batch]
    view2_list = [item["view2"] for item in batch]

    # Pad each view separately
    view1_padded = torch.nn.utils.rnn.pad_sequence(view1_list, batch_first=True, padding_value=0)
    view2_padded = torch.nn.utils.rnn.pad_sequence(view2_list, batch_first=True, padding_value=0)

    # Track actual lengths for masking
    view1_lens = torch.tensor([len(v) for v in view1_list])
    view2_lens = torch.tensor([len(v) for v in view2_list])

    return {
        "view1": view1_padded,
        "view2": view2_padded,
        "view1_lens": view1_lens,
        "view2_lens": view2_lens,
    }

# -----------------------------------------------------------------------------
# JEPA Functions
# -----------------------------------------------------------------------------

def get_last_token_embedding(model, tokens, lengths):
    """
    Get the embedding of the last (non-padded) token for each sequence.
    This is the Enc() function from the JEPA paper.

    Args:
        model: GPT model
        tokens: (B, T) token indices
        lengths: (B,) actual sequence lengths

    Returns:
        embeddings: (B, n_embd) last token embeddings
    """
    B, T = tokens.shape

    # Get position indices
    pos = torch.arange(0, T, dtype=torch.long, device=tokens.device)

    # Token + position embeddings
    tok_emb = model.transformer.wte(tokens)
    pos_emb = model.transformer.wpe(pos)
    x = model.transformer.drop(tok_emb + pos_emb)

    # Pass through transformer blocks
    for block in model.transformer.h:
        x = block(x)

    # Final layer norm
    x = model.transformer.ln_f(x)  # (B, T, n_embd)

    # Extract last token embedding for each sequence
    # lengths[i] - 1 gives the index of the last token
    batch_indices = torch.arange(B, device=tokens.device)
    last_indices = lengths - 1
    embeddings = x[batch_indices, last_indices]  # (B, n_embd)

    return embeddings


def jepa_loss(emb1, emb2):
    """
    Compute JEPA loss: 1 - cosine_similarity.

    Args:
        emb1: (B, n_embd) embeddings from view 1
        emb2: (B, n_embd) embeddings from view 2

    Returns:
        loss: scalar, mean over batch
    """
    # Cosine similarity along embedding dimension
    cos_sim = F.cosine_similarity(emb1, emb2, dim=-1)  # (B,)

    # Loss is 1 - similarity (we want to maximize similarity)
    loss = (1 - cos_sim).mean()

    return loss


def llm_loss(model, tokens):
    """
    Standard next-token prediction loss.

    Args:
        model: GPT model
        tokens: (B, T) token indices

    Returns:
        loss: scalar cross-entropy loss
    """
    # Forward pass
    logits, _ = model(tokens)

    # Shift for next-token prediction: predict token[i+1] from token[i]
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = tokens[:, 1:].contiguous()

    # Cross-entropy loss
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=0  # Ignore padding
    )

    return loss

# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

def train():
    print("=" * 60)
    print("JEPA Finetuning")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Lambda (JEPA): {LAMBDA_JEPA}, Gamma (LLM): {GAMMA_LLM}")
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
    print(f"\nLoading JEPA pairs from {PAIRS_FILE}...")
    dataset = JEPAPairDataset(PAIRS_FILE, max_len=max_seq_len)
    print(f"Total pairs: {len(dataset)}")

    # Split into train/val
    val_size = int(len(dataset) * 0.1)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    print(f"Train pairs: {len(train_dataset)}, Val pairs: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Training loop
    print("\n" + "=" * 60)
    print("Starting JEPA finetuning...")
    print("=" * 60)
    print(f"{'Step':>6} | {'L_total':>8} | {'L_LLM':>8} | {'L_JEPA':>8} | {'CosSim':>8} | {'Time':>8}")
    print("-" * 70)

    os.makedirs("out", exist_ok=True)
    best_val_loss = float("inf")
    global_step = 0
    start_time = time.time()

    for epoch in range(num_epochs):
        model.train()
        epoch_losses = {"total": [], "llm": [], "jepa": [], "cos_sim": []}

        for batch_idx, batch in enumerate(train_loader):
            view1 = batch["view1"].to(device)
            view2 = batch["view2"].to(device)
            view1_lens = batch["view1_lens"].to(device)
            view2_lens = batch["view2_lens"].to(device)

            # Compute LLM loss on view1 (standard next-token prediction)
            loss_llm = llm_loss(model, view1)

            # Compute JEPA loss (embedding similarity between views)
            emb1 = get_last_token_embedding(model, view1, view1_lens)
            emb2 = get_last_token_embedding(model, view2, view2_lens)
            loss_jepa = jepa_loss(emb1, emb2)

            # Combined loss
            loss_total = GAMMA_LLM * loss_llm + LAMBDA_JEPA * loss_jepa

            # Backward pass
            optimizer.zero_grad()
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            # Track metrics
            cos_sim = F.cosine_similarity(emb1, emb2, dim=-1).mean().item()
            epoch_losses["total"].append(loss_total.item())
            epoch_losses["llm"].append(loss_llm.item())
            epoch_losses["jepa"].append(loss_jepa.item())
            epoch_losses["cos_sim"].append(cos_sim)

            # Logging
            if global_step % log_interval == 0:
                elapsed = time.time() - start_time
                mins, secs = divmod(int(elapsed), 60)
                print(f"{global_step:>6} | {loss_total.item():>8.4f} | {loss_llm.item():>8.4f} | {loss_jepa.item():>8.4f} | {cos_sim:>8.4f} | {mins:02d}:{secs:02d}")

            global_step += 1

        # End of epoch evaluation
        print("-" * 70)
        print(f">>> Epoch {epoch + 1}/{num_epochs} complete")
        print(f"    Avg L_total: {np.mean(epoch_losses['total']):.4f}")
        print(f"    Avg L_LLM:   {np.mean(epoch_losses['llm']):.4f}")
        print(f"    Avg L_JEPA:  {np.mean(epoch_losses['jepa']):.4f}")
        print(f"    Avg CosSim:  {np.mean(epoch_losses['cos_sim']):.4f}")

        # Validation
        model.eval()
        val_losses = {"total": [], "llm": [], "jepa": [], "cos_sim": []}

        with torch.no_grad():
            for batch in val_loader:
                view1 = batch["view1"].to(device)
                view2 = batch["view2"].to(device)
                view1_lens = batch["view1_lens"].to(device)
                view2_lens = batch["view2_lens"].to(device)

                loss_llm = llm_loss(model, view1)
                emb1 = get_last_token_embedding(model, view1, view1_lens)
                emb2 = get_last_token_embedding(model, view2, view2_lens)
                loss_jepa = jepa_loss(emb1, emb2)
                loss_total = GAMMA_LLM * loss_llm + LAMBDA_JEPA * loss_jepa
                cos_sim = F.cosine_similarity(emb1, emb2, dim=-1).mean().item()

                val_losses["total"].append(loss_total.item())
                val_losses["llm"].append(loss_llm.item())
                val_losses["jepa"].append(loss_jepa.item())
                val_losses["cos_sim"].append(cos_sim)

        val_total = np.mean(val_losses["total"])
        print(f"    Val L_total: {val_total:.4f}")
        print(f"    Val L_LLM:   {np.mean(val_losses['llm']):.4f}")
        print(f"    Val L_JEPA:  {np.mean(val_losses['jepa']):.4f}")
        print(f"    Val CosSim:  {np.mean(val_losses['cos_sim']):.4f}")

        # Save best model
        if val_total < best_val_loss:
            best_val_loss = val_total
            torch.save({
                "model": model.state_dict(),
                "config": config,
                "epoch": epoch + 1,
                "val_loss": best_val_loss,
                "lambda_jepa": LAMBDA_JEPA,
                "gamma_llm": GAMMA_LLM,
            }, OUTPUT_MODEL)
            print(f"    >>> New best model saved! (val_loss={best_val_loss:.4f})")

        print("-" * 70)

    # Final summary
    total_time = time.time() - start_time
    mins, secs = divmod(int(total_time), 60)

    print("\n" + "=" * 60)
    print("JEPA Finetuning complete!")
    print(f"Total time: {mins}m {secs}s")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {OUTPUT_MODEL}")
    print("=" * 60)

    # Generate sample
    print("\n--- Sample generation ---")
    generate_sample(model)


def generate_sample(model):
    """Generate a sample from the JEPA-finetuned model."""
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
