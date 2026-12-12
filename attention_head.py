"""Step 2: one causal self-attention head, written by hand.

Run:  python attention_head.py
Each section prints something you can check against the explanation.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)


class Head(nn.Module):
    """One head of causal self-attention.

    Every position t emits three vectors from its embedding x_t:
      query q_t  "what am I looking for?"
      key   k_t  "what do I contain?"
      value v_t  "what will I hand over if you attend to me?"
    The output at t is a weighted average of the values v_s for s <= t,
    with weights softmax_s(q_t . k_s / sqrt(head_size)).
    """

    def __init__(self, n_embd: int, head_size: int, block_size: int):
        super().__init__()
        self.head_size = head_size
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Lower-triangular mask: row t has ones in columns 0..t.
        # A buffer moves with .to(device) but is not a trainable parameter.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x, return_weights: bool = False):
        B, T, C = x.shape
        q = self.query(x)  # (B, T, hs)
        k = self.key(x)    # (B, T, hs)
        v = self.value(x)  # (B, T, hs)

        # Affinities between every pair of positions: (B, T, hs) @ (B, hs, T) -> (B, T, T)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_size)
        # Causal mask: position t may not look at s > t. -inf becomes 0 after softmax.
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)  # each row sums to 1
        out = weights @ v  # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return (out, weights) if return_weights else out


def section(title):
    print(f"\n=== {title} ===")


if __name__ == "__main__":
    # ------------------------------------------------------------------
    section("A. The matrix trick: averaging the past with one matmul")
    T = 4
    x = torch.arange(1.0, T + 1).unsqueeze(-1)  # values 1,2,3,4 at positions 0..3
    w = torch.tril(torch.ones(T, T))
    w = w / w.sum(dim=1, keepdim=True)  # each row = uniform average over allowed positions
    print("weights (row t = how position t mixes positions 0..t):")
    print(w)
    print("w @ x  -> running mean of the past:", (w @ x).squeeze().tolist())
    print("Attention is this, but with *learned, data-dependent* weights instead of uniform ones.")

    # ------------------------------------------------------------------
    section("B. A real head on random embeddings")
    B, T, C, hs = 2, 6, 32, 16
    head = Head(n_embd=C, head_size=hs, block_size=8)
    x = torch.randn(B, T, C)
    out, wts = head(x, return_weights=True)
    print(f"input {tuple(x.shape)} -> output {tuple(out.shape)}")
    torch.set_printoptions(precision=2, sci_mode=False)
    print("attention weights for batch 0 (upper triangle must be 0):")
    print(wts[0].detach())
    print("row sums:", wts[0].sum(-1).detach().tolist())

    # ------------------------------------------------------------------
    section("C. Causality check: changing the future must not change the past")
    x2 = x.clone()
    x2[:, 4:, :] = torch.randn(B, T - 4, C)  # overwrite positions 4 and 5
    out2 = head(x2)
    print("max |diff| at positions 0-3:", (out[:, :4] - out2[:, :4]).abs().max().item())
    print("max |diff| at positions 4-5:", (out[:, 4:] - out2[:, 4:]).abs().max().item())

    # ------------------------------------------------------------------
    section("D. Why divide by sqrt(head_size)?")
    for d in (16, 256):
        q = torch.randn(1000, d)
        k = torch.randn(1000, d)
        raw = (q * k).sum(-1)
        print(f"head_size={d:>3}: var(q.k) = {raw.var():6.1f}   var(q.k/sqrt(d)) = {(raw / math.sqrt(d)).var():.2f}")
    logits = torch.tensor([0.1, -0.2, 0.3, -0.2, 0.5])
    print("softmax(s)     :", F.softmax(logits, -1).tolist())
    print("softmax(s * 16):", F.softmax(logits * 16, -1).tolist())
    print("Unscaled, the softmax saturates towards one-hot: each token attends to")
    print("one other token, and gradients through the other weights vanish.")

    # ------------------------------------------------------------------
    section("E. Match PyTorch's fused implementation")
    q, k, v = head.query(x), head.key(x), head.value(x)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    print("max |ours - F.scaled_dot_product_attention| =", (out - ref).abs().max().item())
