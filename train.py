"""
Training script for nanoGPT on TinyStories.

Features:
- Detailed logging: loss, perplexity, tokens/sec, learning rate
- Running averages for smooth progress tracking
- Periodic evaluation on validation set
- Checkpoint saving
"""

import os
import time
import math
import numpy as np
import torch
import tiktoken
from model import GPT, GPTConfig

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

# Model
config = GPTConfig(
    vocab_size=50257,   # GPT-2 tokenizer vocab size
    block_size=256,     # Context length
    n_layer=4,          # Transformer blocks
    n_head=4,           # Attention heads
    n_embd=128,         # Embedding dimension (32 per head)
    dropout=0.1,        # Dropout rate
)

# Training
batch_size = 32           # Sequences per batch
max_iters = 3000          # Total training iterations
eval_interval = 200       # Evaluate every N iters
eval_iters = 50           # How many batches for evaluation
save_interval = 1000      # Save checkpoint every N iters
log_interval = 10         # Log every N iters

# Optimizer
learning_rate = 3e-4      # Peak learning rate
weight_decay = 0.1        # L2 regularization
beta1 = 0.9               # AdamW beta1
beta2 = 0.95              # AdamW beta2
grad_clip = 1.0           # Gradient clipping threshold

# Learning rate schedule
warmup_iters = 100        # Linear warmup steps
lr_decay_iters = 3000     # When to stop decay (usually = max_iters)
min_lr = 3e-5             # Minimum LR (10% of peak)

# Device
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------

def load_data():
    """Load pre-tokenized data from binary files."""
    train_data = np.memmap("data/train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap("data/val.bin", dtype=np.uint16, mode="r")
    return train_data, val_data

def get_batch(data, batch_size, block_size, device):
    """Get a random batch of sequences."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i+block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i+1:i+1+block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)

# -----------------------------------------------------------------------------
# Learning rate schedule
# -----------------------------------------------------------------------------

def get_lr(iter_num):
    """Learning rate schedule: linear warmup + cosine decay."""
    if iter_num < warmup_iters:
        return learning_rate * (iter_num + 1) / warmup_iters
    if iter_num > lr_decay_iters:
        return min_lr
    decay_ratio = (iter_num - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------

@torch.no_grad()
def estimate_loss(model, train_data, val_data):
    """Estimate loss on train and val sets."""
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, config.block_size, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = np.mean(losses)
    model.train()
    return out

# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------

def train():
    print("=" * 60)
    print("nanoGPT Training on TinyStories")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Model: {config.n_layer} layers, {config.n_head} heads, {config.n_embd} embed dim")
    print(f"Block size: {config.block_size}, Batch size: {batch_size}")
    print(f"Max iterations: {max_iters}")
    print("=" * 60)

    # Load data
    train_data, val_data = load_data()
    print(f"Train tokens: {len(train_data):,}")
    print(f"Val tokens: {len(val_data):,}")
    tokens_per_iter = batch_size * config.block_size
    print(f"Tokens per iteration: {tokens_per_iter:,}")
    print("=" * 60)

    # Create model
    model = GPT(config).to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(beta1, beta2),
        weight_decay=weight_decay,
    )

    # Create output directory
    os.makedirs("out", exist_ok=True)

    # Training state
    best_val_loss = float("inf")
    running_loss = 0.0
    running_count = 0
    start_time = time.time()
    iter_time = time.time()

    print("\nStarting training...\n")
    print(f"{'Iter':>6} | {'Loss':>8} | {'Avg Loss':>8} | {'PPL':>8} | {'LR':>10} | {'Tok/s':>10} | {'Time':>8}")
    print("-" * 80)

    for iter_num in range(max_iters):
        # Update learning rate
        lr = get_lr(iter_num)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Get batch and compute loss
        x, y = get_batch(train_data, batch_size, config.block_size, device)
        _, loss = model(x, y)

        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        # Track running loss
        running_loss += loss.item()
        running_count += 1

        # Logging
        if iter_num % log_interval == 0:
            now = time.time()
            dt = now - iter_time
            iter_time = now
            elapsed = now - start_time

            avg_loss = running_loss / running_count
            ppl = math.exp(min(avg_loss, 20))  # Cap to avoid overflow
            tokens_per_sec = tokens_per_iter * log_interval / dt if dt > 0 else 0

            # Format elapsed time
            mins, secs = divmod(int(elapsed), 60)
            time_str = f"{mins:02d}:{secs:02d}"

            print(f"{iter_num:>6} | {loss.item():>8.4f} | {avg_loss:>8.4f} | {ppl:>8.1f} | {lr:>10.2e} | {tokens_per_sec:>10.0f} | {time_str:>8}")

        # Evaluation
        if iter_num > 0 and iter_num % eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data)
            train_ppl = math.exp(min(losses['train'], 20))
            val_ppl = math.exp(min(losses['val'], 20))

            print("-" * 80)
            print(f">>> EVAL iter {iter_num}")
            print(f"    Train loss: {losses['train']:.4f} | Train PPL: {train_ppl:.1f}")
            print(f"    Val loss:   {losses['val']:.4f} | Val PPL:   {val_ppl:.1f}")

            # Save best model
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                torch.save({
                    "model": model.state_dict(),
                    "config": config,
                    "iter_num": iter_num,
                    "val_loss": best_val_loss,
                }, "out/best_model.pt")
                print(f"    >>> New best model saved! (val_loss={best_val_loss:.4f})")

            print("-" * 80)

            # Reset running average after eval
            running_loss = 0.0
            running_count = 0

        # Periodic checkpoint
        if iter_num > 0 and iter_num % save_interval == 0:
            torch.save({
                "model": model.state_dict(),
                "config": config,
                "iter_num": iter_num,
                "optimizer": optimizer.state_dict(),
            }, f"out/ckpt_{iter_num}.pt")
            print(f">>> Checkpoint saved: out/ckpt_{iter_num}.pt")

    # Final summary
    total_time = time.time() - start_time
    mins, secs = divmod(int(total_time), 60)

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Total time: {mins}m {secs}s")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation PPL: {math.exp(min(best_val_loss, 20)):.1f}")
    print("=" * 60)

    # Save final model
    torch.save({
        "model": model.state_dict(),
        "config": config,
        "iter_num": max_iters,
    }, "out/final_model.pt")

    # Generate sample
    print("\n--- Sample generation ---\n")
    generate_sample(model)

# -----------------------------------------------------------------------------
# Sample generation
# -----------------------------------------------------------------------------

def generate_sample(model):
    """Generate a sample from the model."""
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

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    train()
