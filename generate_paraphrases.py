"""
Generate story-paraphrase pairs using OpenAI API.

Uses GPT-5 mini with structured output to create paraphrases
of TinyStories for JEPA finetuning. Runs async for speed.
"""

import os
import json
import random
import time
import asyncio
from pathlib import Path

import pyarrow.parquet as pq
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel

# Load API key from .env
load_dotenv()

# Configuration
NUM_PAIRS = 2000          # How many paraphrase pairs to generate
PARQUET_DIR = "data/tinystories/data"
OUTPUT_FILE = "data/jepa_pairs.jsonl"
MODEL = "gpt-4o-mini"     # Model to use
SEED = 42
MAX_CONCURRENT = 50       # Max parallel requests (adjust based on rate limits)

# Structured output schema
class ParaphraseOutput(BaseModel):
    paraphrase: str


SYSTEM_PROMPT = """You are a paraphrasing assistant. Given a children's story, create a paraphrase that:
1. Preserves ALL semantic content and plot points exactly
2. Uses different vocabulary and sentence structure
3. Maintains the same reading level (simple, for children)
4. Does NOT add or remove any information
5. Keeps roughly the same length

Return only the paraphrased story."""


def load_stories(num_stories: int) -> list[str]:
    """Load random stories from TinyStories parquet files."""
    random.seed(SEED)

    print("Loading TinyStories...")
    parquet_files = [
        os.path.join(PARQUET_DIR, f)
        for f in os.listdir(PARQUET_DIR)
        if f.startswith("train") and f.endswith(".parquet")
    ]

    all_stories = []
    for pf in parquet_files:
        table = pq.read_table(pf)
        stories = table["text"].to_pylist()
        all_stories.extend(stories)

    print(f"Total stories available: {len(all_stories):,}")

    # Filter for reasonable length (not too short, not too long)
    filtered = [s for s in all_stories if 200 < len(s) < 2000]
    print(f"After length filter: {len(filtered):,}")

    # Random sample
    sampled = random.sample(filtered, min(num_stories, len(filtered)))
    print(f"Sampled: {len(sampled)} stories")

    return sampled


async def generate_paraphrase(client: AsyncOpenAI, story: str, idx: int, semaphore: asyncio.Semaphore) -> tuple[int, str, str | None]:
    """Generate a paraphrase for a single story."""
    async with semaphore:
        try:
            response = await client.responses.parse(
                model=MODEL,
                instructions=SYSTEM_PROMPT,
                input=story,
                text_format=ParaphraseOutput,
            )
            return (idx, story, response.output_parsed.paraphrase)
        except Exception as e:
            print(f"  [ERROR idx={idx}] {e}")
            return (idx, story, None)


async def main():
    # Check for API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not found in .env file")
        return

    client = AsyncOpenAI(api_key=api_key)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    # Load stories
    stories = load_stories(NUM_PAIRS)

    # Create output directory
    Path("data").mkdir(exist_ok=True)

    print(f"\n{'='*70}")
    print(f"Generating {len(stories)} paraphrases with {MAX_CONCURRENT} concurrent requests")
    print(f"Model: {MODEL}")
    print(f"{'='*70}\n")

    # Create all tasks
    tasks = [
        generate_paraphrase(client, story, idx, semaphore)
        for idx, story in enumerate(stories)
    ]

    # Track progress
    pairs = []
    completed = 0
    errors = 0
    start_time = time.time()
    last_log_time = start_time

    # Process as they complete
    for coro in asyncio.as_completed(tasks):
        idx, story, paraphrase = await coro
        completed += 1

        if paraphrase:
            pairs.append({
                "id": idx,
                "view1": story,
                "view2": paraphrase,
            })
        else:
            errors += 1

        # Log every 20 completions or every 5 seconds
        now = time.time()
        if completed % 20 == 0 or (now - last_log_time) > 5:
            elapsed = now - start_time
            rate = completed / elapsed if elapsed > 0 else 0
            eta = (len(stories) - completed) / rate if rate > 0 else 0

            print(f"[{completed:4d}/{len(stories)}] {len(pairs)} pairs | {errors} errors | {rate:.1f} req/s | ETA: {eta:.0f}s")

            # Show example every 100
            if completed % 100 == 0 and paraphrase:
                print(f"  --- Example (idx={idx}) ---")
                print(f"  ORIG: {story[:120]}...")
                print(f"  PARA: {paraphrase[:120]}...")
                print()

            last_log_time = now

    # Save to jsonl
    with open(OUTPUT_FILE, "w") as f:
        for pair in sorted(pairs, key=lambda x: x["id"]):
            f.write(json.dumps(pair) + "\n")

    total_time = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"DONE!")
    print(f"Generated {len(pairs)} pairs in {total_time:.1f}s ({len(pairs)/total_time:.1f} pairs/sec)")
    print(f"Errors: {errors}")
    print(f"Saved to {OUTPUT_FILE}")
    print(f"{'='*70}")

    # Show final examples
    if pairs:
        print("\n--- Final Examples ---\n")
        for i in range(min(3, len(pairs))):
            p = pairs[i]
            print(f"[{i+1}] ORIGINAL:")
            print(f"    {p['view1'][:200]}...")
            print(f"    PARAPHRASE:")
            print(f"    {p['view2'][:200]}...")
            print()


if __name__ == "__main__":
    asyncio.run(main())
