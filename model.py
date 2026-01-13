"""
nanoGPT model implementation.

A minimal GPT implementation following Karpathy's nanoGPT.
Designed to be simple, readable, and easy to modify for JEPA experiments.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class GPTConfig:
    """Configuration for GPT model."""
    vocab_size: int = 50257   # GPT-2 vocab size
    block_size: int = 256     # Maximum sequence length
    n_layer: int = 4          # Number of transformer blocks
    n_head: int = 4           # Number of attention heads
    n_embd: int = 128         # Embedding dimension
    dropout: float = 0.1      # Dropout probability


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.

    Each token can only attend to previous tokens (causal mask).
    This is what makes GPT autoregressive.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # Key, Query, Value projections combined into one matrix for efficiency
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

        self.dropout = nn.Dropout(config.dropout)

        # Causal mask: lower triangular matrix
        # Registered as buffer so it moves to GPU with model but isn't a parameter
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size)
        )

    def forward(self, x):
        B, T, C = x.shape  # Batch, Sequence length, Embedding dim

        # Compute Q, K, V for all heads in parallel
        qkv = self.c_attn(x)  # (B, T, 3*C)
        q, k, v = qkv.split(self.n_embd, dim=2)  # Each is (B, T, C)

        # Reshape for multi-head attention: (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        # att[i,j] = how much position i attends to position j
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))

        # Apply causal mask: positions can only attend to earlier positions
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        # Apply attention to values
        y = att @ v  # (B, n_head, T, head_dim)

        # Reshape back: (B, n_head, T, head_dim) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        return self.c_proj(y)


class MLP(nn.Module):
    """
    Feed-forward network in each transformer block.

    Expands to 4x hidden dim, applies GELU, then projects back down.
    This is where most of the model's parameters live.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.gelu(x)  # GELU activation (smoother than ReLU)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """
    One transformer block: attention + MLP with residual connections.

    Uses pre-LayerNorm (LN before attention/MLP) which is more stable
    than the original post-LN from "Attention is All You Need".
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        # Residual connection around attention
        x = x + self.attn(self.ln_1(x))
        # Residual connection around MLP
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """
    The full GPT model.

    Architecture:
    1. Token embeddings + Position embeddings
    2. Stack of transformer blocks
    3. Final LayerNorm
    4. Linear head to predict next token
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            # Token embedding: vocab_size -> n_embd
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            # Position embedding: block_size -> n_embd
            wpe = nn.Embedding(config.block_size, config.n_embd),
            # Dropout after embeddings
            drop = nn.Dropout(config.dropout),
            # Stack of transformer blocks
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            # Final layer norm
            ln_f = nn.LayerNorm(config.n_embd),
        ))

        # Output head: n_embd -> vocab_size
        # Weight tying: share weights with token embedding (saves parameters)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

        # Initialize weights
        self.apply(self._init_weights)

        # Count parameters
        n_params = sum(p.numel() for p in self.parameters())
        print(f"Model parameters: {n_params:,}")

    def _init_weights(self, module):
        """Initialize weights with small values for stable training."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        Forward pass.

        Args:
            idx: Token indices, shape (B, T)
            targets: Target token indices for loss computation, shape (B, T)

        Returns:
            logits: Predicted token logits, shape (B, T, vocab_size)
            loss: Cross-entropy loss if targets provided, else None
        """
        B, T = idx.shape
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block_size {self.config.block_size}"

        # Get position indices
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)

        # Token + position embeddings
        tok_emb = self.transformer.wte(idx)  # (B, T, n_embd)
        pos_emb = self.transformer.wpe(pos)  # (T, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)

        # Pass through transformer blocks
        for block in self.transformer.h:
            x = block(x)

        # Final layer norm
        x = self.transformer.ln_f(x)

        # Project to vocabulary
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate new tokens autoregressively.

        Args:
            idx: Starting token indices, shape (B, T)
            max_new_tokens: How many tokens to generate
            temperature: Higher = more random, lower = more deterministic
            top_k: If set, only sample from top k most likely tokens
        """
        for _ in range(max_new_tokens):
            # Crop to block_size if needed
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]

            # Get predictions
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # Last position only

            # Optional top-k sampling
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # Sample from distribution
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
