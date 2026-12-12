"""Step 3: the full GPT, with grouped-query attention as a single config switch.

    n_kv_head == n_head      -> standard multi-head attention (MHA)
    1 < n_kv_head < n_head   -> grouped-query attention (GQA)
    n_kv_head == 1           -> multi-query attention (MQA)

Run:  python model.py
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from attention_head import Head


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 128     # maximum context length T
    n_layer: int = 4          # L
    n_head: int = 8           # H: number of query heads
    n_kv_head: int = 8        # G: number of key/value heads (groups)
    n_embd: int = 128         # C
    dropout: float = 0.0
    bias: bool = False        # biases in Linear/LayerNorm (False is slightly better and faster)

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


# ----------------------------------------------------------------------------
# Multi-head attention, the naive way: H independent Heads from step 2, concatenated.
# Used in model.ipynb to show the batched version below computes exactly the same thing.
# ----------------------------------------------------------------------------
class MultiHeadAttentionNaive(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int):
        super().__init__()
        hd = n_embd // n_head
        self.heads = nn.ModuleList([Head(n_embd, hd, block_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_head * hd, n_embd, bias=False)  # W_O

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))


# ----------------------------------------------------------------------------
# KV cache for generation: stores the G distinct key/value heads (not H copies).
# ----------------------------------------------------------------------------
class KVCache:
    """Preallocated keys/values for one layer: shape (B, G, max_len, head_dim) each.

    bucket=None: attention reads exactly the `len` positions written so far, so the attention shapes
    change at every decoding step. bucket=k: it reads the buffer rounded up to a multiple of k (the
    padding is masked out), so shapes change only every k steps. Some GPU backends compile kernels
    per shape, and then fewer distinct shapes means less overhead.
    """

    def __init__(self, batch: int, n_kv_head: int, max_len: int, head_dim: int, device=None, dtype=None,
                 bucket: int | None = None):
        self.k = torch.zeros(batch, n_kv_head, max_len, head_dim, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.len, self.max_len, self.bucket = 0, max_len, bucket

    def append(self, k, v):
        """Write the new keys/values; return (keys, values, number of valid positions)."""
        T = k.shape[2]
        self.k[:, :, self.len:self.len + T] = k
        self.v[:, :, self.len:self.len + T] = v
        self.len += T
        n = self.len if self.bucket is None else min(-(-self.len // self.bucket) * self.bucket, self.max_len)
        return self.k[:, :, :n], self.v[:, :, :n], self.len

    @property
    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2


# ----------------------------------------------------------------------------
# Batched causal self-attention with H query heads and G key/value heads.
# ----------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        assert cfg.n_head % cfg.n_kv_head == 0, "n_head must be divisible by n_kv_head"
        self.n_head, self.n_kv_head, self.head_dim = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        C, hd = cfg.n_embd, cfg.head_dim
        self.q_proj = nn.Linear(C, cfg.n_head * hd, bias=cfg.bias)     # H query heads
        self.k_proj = nn.Linear(C, cfg.n_kv_head * hd, bias=cfg.bias)  # G key heads
        self.v_proj = nn.Linear(C, cfg.n_kv_head * hd, bias=cfg.bias)  # G value heads
        self.o_proj = nn.Linear(cfg.n_head * hd, C, bias=cfg.bias)     # W_O
        self.attn_dropout = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, cache: "KVCache | None" = None):
        B, T, C = x.shape
        H, G, hd = self.n_head, self.n_kv_head, self.head_dim
        # (B, T, H*hd) -> (B, T, H, hd) -> (B, H, T, hd): heads become a batch-like dimension
        q = self.q_proj(x).view(B, T, H, hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, G, hd).transpose(1, 2)   # (B, G, T, hd)
        v = self.v_proj(x).view(B, T, G, hd).transpose(1, 2)
        if cache is not None:
            # Generation: store this step's G key/value heads, attend over everything cached so far.
            k_all, v_all, n_valid = cache.append(k, v)
            y = self.grouped_attention(q, k_all, v_all, n_valid)
        else:
            if G != H:
                # Query head h uses key/value group h // (H // G): consecutive query heads share a group.
                k = k.repeat_interleave(H // G, dim=1)          # (B, H, T, hd)
                v = v.repeat_interleave(H // G, dim=1)
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.attn_dropout if self.training else 0.0
            )                                                    # (B, H, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, H * hd)    # concatenate the heads
        return self.resid_dropout(self.o_proj(y))

    @staticmethod
    def grouped_attention(q, k, v, n_valid: int | None = None):
        """Causal attention for H query heads over G key/value heads WITHOUT copying K and V.

        q: (B, H, T, hd) for the T newest positions; k, v: (B, G, Tk, hd), of which the first n_valid
        positions are real (the rest is bucket padding). Query head h = g*r + j belongs to group g
        (r = H/G). Stacking a group's r query heads along the time axis turns q into (B, G, r*T, hd),
        so one ordinary batched matmul against that group's keys serves all r heads.
        """
        B, H, T, hd = q.shape
        G, Tk = k.shape[1], k.shape[2]
        n_valid = Tk if n_valid is None else n_valid
        r = H // G
        qg = q.reshape(B, G, r * T, hd)
        S = qg @ k.transpose(-2, -1) / math.sqrt(hd)                        # (B, G, r*T, Tk)
        if T > 1 or n_valid < Tk:
            # new query i sits at absolute position n_valid - T + i and may see keys j <= n_valid - T + i
            # (this also hides any padding at positions >= n_valid)
            allowed = torch.ones(T, Tk, dtype=torch.bool, device=q.device).tril(diagonal=n_valid - T)
            S = S.view(B, G, r, T, Tk).masked_fill(~allowed, float("-inf")).view(B, G, r * T, Tk)
        y = F.softmax(S, dim=-1) @ v                                        # (B, G, r*T, hd)
        return y.view(B, H, T, hd)


class MLP(nn.Module):
    """Position-wise feed-forward network: C -> 4C -> C, applied to each token separately."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.fc2 = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    """Pre-LayerNorm transformer block: x + Attn(LN(x)), then x + MLP(LN(x))."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x, cache: "KVCache | None" = None):
        x = x + self.attn(self.ln1(x), cache)   # communication: tokens exchange information
        x = x + self.mlp(self.ln2(x))    # computation: each token processes what it gathered
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight   # weight tying: one matrix embeds and un-embeds

        self.apply(self._init_weights)
        # GPT-2 scaled init: each block adds 2 terms to the residual stream, so shrink the
        # layers that write into it by 1/sqrt(2L) to keep the stream's variance from growing with depth.
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, caches: "list[KVCache] | None" = None):
        B, T = idx.shape
        start = caches[0].len if caches is not None else 0      # positions already in the cache
        assert start + T <= self.cfg.block_size, f"sequence length {start + T} > block_size {self.cfg.block_size}"
        pos = torch.arange(start, start + T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))   # (B, T, C)
        for i, block in enumerate(self.blocks):
            x = block(x, caches[i] if caches is not None else None)
        logits = self.lm_head(self.ln_f(x))                      # (B, T, vocab_size)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None,
                 generator: torch.Generator | None = None):
        """Autoregressive sampling: repeatedly predict p(next | context), sample, append.

        temperature == 0 means greedy decoding (always take the most likely character).
        This version recomputes the whole context every step (no KV cache); step 5 adds one.
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]          # the model can only see block_size tokens
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]                         # only the last position predicts the next token
            if temperature == 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

    def new_caches(self, batch: int, max_len: int | None = None, bucket: int | None = None) -> "list[KVCache]":
        p = self.tok_emb.weight
        return [KVCache(batch, self.cfg.n_kv_head, max_len or self.cfg.block_size, self.cfg.head_dim,
                        device=p.device, dtype=p.dtype, bucket=bucket) for _ in self.blocks]

    @torch.no_grad()
    def generate_cached(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None,
                        generator: torch.Generator | None = None, bucket: int | None = None):
        """Same as generate(), but with a KV cache: after one pass over the prompt (the "prefill"),
        each step feeds only the newest token and reuses cached keys/values. Limited to block_size."""
        B, T0 = idx.shape
        assert T0 + max_new_tokens <= self.cfg.block_size, "generate_cached cannot go past block_size"
        caches = self.new_caches(B, T0 + max_new_tokens, bucket=bucket)
        logits, _ = self(idx, caches=caches)                     # prefill: fill the cache with the prompt
        for _ in range(max_new_tokens):
            last = logits[:, -1, :]
            if temperature == 0:
                nxt = last.argmax(dim=-1, keepdim=True)
            else:
                last = last / temperature
                if top_k is not None:
                    kth = torch.topk(last, min(top_k, last.size(-1))).values[:, [-1]]
                    last = last.masked_fill(last < kth, float("-inf"))
                nxt = torch.multinomial(F.softmax(last, dim=-1), 1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
            logits, _ = self(nxt, caches=caches)                 # decode: one new token per step
        return idx

    def num_params(self, non_embedding: bool = True) -> int:
        """Parameter count. The tied token embedding is counted once; position embeddings
        are excluded when non_embedding=True (the usual convention in scaling-law papers)."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.pos_emb.weight.numel()
        return n


def kv_cache_bytes(cfg: GPTConfig, seq_len: int, batch: int = 1, bytes_per_value: int = 2) -> int:
    """Memory to cache keys and values for `batch` sequences of `seq_len` tokens: 2·L·G·hd·T·B·bytes."""
    return 2 * cfg.n_layer * cfg.n_kv_head * cfg.head_dim * seq_len * batch * bytes_per_value


if __name__ == "__main__":
    from data import load_data, get_batch

    torch.manual_seed(1337)
    tok, train, val = load_data()
    print(f"{'config':<12} {'params':>9} {'attn params/layer':>18} {'KV cache/token':>15}")
    for G in (8, 4, 2, 1):
        cfg = GPTConfig(vocab_size=tok.vocab_size, n_kv_head=G)
        m = GPT(cfg)
        attn = sum(p.numel() for p in m.blocks[0].attn.parameters())
        name = {8: "MHA (G=8)", 1: "MQA (G=1)"}.get(G, f"GQA (G={G})")
        print(f"{name:<12} {m.num_params():>9,} {attn:>18,} {kv_cache_bytes(cfg, 1):>13,} B")

    cfg = GPTConfig(vocab_size=tok.vocab_size)
    model = GPT(cfg)
    x, y = get_batch(train, cfg.block_size, 16)
    logits, loss = model(x, y)
    print(f"\nlogits {tuple(logits.shape)}; initial loss {loss.item():.4f} (ln {tok.vocab_size} = {math.log(tok.vocab_size):.4f})")
