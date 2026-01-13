"""
Data preparation script for nanoGPT on TinyStories.

Loads 10k random samples from TinyStories parquet files,
tokenizes with GPT-2 tokenizer, saves as binary files.
"""

import os
import random
import tiktoken
import numpy as np
import pyarrow.parquet as pq

# Configuration
NUM_SAMPLES = 10000  # How many stories to use
VAL_RATIO = 0.1      # 10% for validation
SEED = 42
PARQUET_DIR = "data/tinystories/data"

def main():
    random.seed(SEED)
    np.random.seed(SEED)

    # Load all training parquet files
    print("Loading TinyStories parquet files...")
    parquet_files = [
        os.path.join(PARQUET_DIR, f)
        for f in os.listdir(PARQUET_DIR)
        if f.startswith("train") and f.endswith(".parquet")
    ]

    # Read and combine all stories
    all_stories = []
    for pf in parquet_files:
        print(f"  Reading {os.path.basename(pf)}...")
        table = pq.read_table(pf)
        stories = table["text"].to_pylist()
        all_stories.extend(stories)

    print(f"Total stories available: {len(all_stories):,}")

    # Randomly sample NUM_SAMPLES stories
    print(f"Randomly sampling {NUM_SAMPLES} stories...")
    stories = random.sample(all_stories, NUM_SAMPLES)

    # Tokenize with GPT-2 tokenizer
    print("Tokenizing with GPT-2 tokenizer...")
    enc = tiktoken.get_encoding("gpt2")

    all_tokens = []
    for i, story in enumerate(stories):
        tokens = enc.encode_ordinary(story)
        all_tokens.extend(tokens)
        if (i + 1) % 2000 == 0:
            print(f"  Tokenized {i+1}/{NUM_SAMPLES} stories...")

    all_tokens = np.array(all_tokens, dtype=np.uint16)
    print(f"Total tokens: {len(all_tokens):,}")

    # Split into train and validation
    n_val = int(len(all_tokens) * VAL_RATIO)
    val_tokens = all_tokens[:n_val]
    train_tokens = all_tokens[n_val:]

    print(f"Train tokens: {len(train_tokens):,}")
    print(f"Val tokens: {len(val_tokens):,}")

    # Save as binary files
    train_tokens.tofile("data/train.bin")
    val_tokens.tofile("data/val.bin")
    print("Saved to data/train.bin and data/val.bin")

    # Save sample stories for reference
    with open("data/sample_stories.txt", "w") as f:
        for i in range(5):
            f.write(f"=== Story {i+1} ===\n")
            f.write(stories[i])
            f.write("\n\n")
    print("Saved 5 sample stories to data/sample_stories.txt")

if __name__ == "__main__":
    main()
