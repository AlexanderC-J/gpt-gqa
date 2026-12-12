"""Profile one KV-cached decoding step, to explain why MQA decodes slowly on MPS.

Three experiments, each run for G = 8, 4, 2, 1 key/value heads (H = 8 query heads):

  1. A full model decoding step, comparing the current attention with two alternatives:
     PyTorch's fused scaled_dot_product_attention(enable_gqa=True), and a bucketed cache whose
     attention shapes change only every 128 tokens. Runs first, on shapes nothing has used yet.
  2. Attention kernel alone at a FIXED context length (the same shape on every call) versus a
     GROWING context length (a new shape on every call, as in real decoding). If a backend compiles
     or selects kernels per shape, the growing case pays that cost and the fixed case doesn't.
  3. The pieces of one step at a fixed shape: the cache write, Q·Kᵀ, softmax, A·V.

Usage:  python profile_decode.py            (about 1-2 minutes on an M4 Max)
        python profile_decode.py --quick    (tiny smoke test)
Writes results/profile.json and prints tables.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig, CausalSelfAttention
from train import pick_device, sync

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--device", default="auto")
args = ap.parse_args()

device = pick_device(args.device)
B, H, HD = (16, 8, 64) if not args.quick else (2, 8, 16)
CONTEXTS = [128, 1024] if not args.quick else [32, 64]
N_CALLS = 100 if not args.quick else 10
N_LAYER, N_EMBD = (8, 512) if not args.quick else (2, 128)
MAX_LEN = max(CONTEXTS) + 200 + 3 * (N_CALLS + 10) + 256
GS = [8, 4, 2, 1]
print(f"device={device}  torch={torch.__version__}  B={B} H={H} head_dim={HD}")


def timed(fn, n, warmup=5):
    """Mean seconds per call over n calls; one sync at the end, so GPU work is fully counted."""
    for i in range(warmup):
        fn(-1 - i)
    sync(device)
    t0 = time.perf_counter()
    for i in range(n):
        fn(i)
    sync(device)
    return (time.perf_counter() - t0) / n


def sdpa_gqa(q, k, v, n_valid=None):
    # prefill (several new queries, empty cache before) needs the causal mask; a 1-token decode step doesn't
    return F.scaled_dot_product_attention(q, k, v, is_causal=q.shape[2] > 1, enable_gqa=True)


def sdpa_repeat(q, k, v, n_valid=None):
    r = q.shape[1] // k.shape[1]
    return F.scaled_dot_product_attention(q, k.repeat_interleave(r, 1), v.repeat_interleave(r, 1))


try:   # enable_gqa needs PyTorch >= 2.5 and backend support
    _q = torch.randn(1, 8, 1, 16, device=device); _k = torch.randn(1, 2, 4, 16, device=device)
    sdpa_gqa(_q, _k, _k); HAS_GQA = True
except Exception as e:
    HAS_GQA = False
    print("note: scaled_dot_product_attention(enable_gqa=True) unavailable here:", type(e).__name__)

out = {"meta": {"device": device, "torch": torch.__version__, "B": B, "H": H, "head_dim": HD}, "attention": [], "parts": [], "full_step": []}
torch.manual_seed(0)

# Run first, so its timings can't benefit from shapes already seen by the micro-benchmarks.
# ---------------------------------------------------------------- 3. full decoding step
print("\n1. Full model decoding step (ms per step, real decoding: context grows by 1 each step)")
cols = ["current", "bucket128"] + (["sdpa_gqa"] if HAS_GQA else [])
print(f"{'G':>3} {'context':>8} | " + " ".join(f"{c:>10}" for c in cols))
original = CausalSelfAttention.__dict__["grouped_attention"]   # the staticmethod object itself
for G in GS:
    cfg = GPTConfig(vocab_size=65, block_size=MAX_LEN, n_layer=N_LAYER, n_embd=N_EMBD, n_head=H, n_kv_head=G)
    torch.manual_seed(0)
    model = GPT(cfg).to(device).eval()
    for T in CONTEXTS:
        res = {"n_kv_head": G, "context": T}
        for col in cols:
            CausalSelfAttention.grouped_attention = staticmethod(sdpa_gqa) if col == "sdpa_gqa" else original
            caches = model.new_caches(B, MAX_LEN, bucket=128 if col == "bucket128" else None)
            with torch.no_grad():
                logits, _ = model(torch.randint(0, 65, (B, T), device=device), caches=caches)   # prefill
                state = {"logits": logits}

                def step(i):
                    state["logits"], _ = model(state["logits"][:, -1:].argmax(-1), caches=caches)
                res[f"{col}_ms"] = 1e3 * timed(step, N_CALLS // 2, warmup=10)
            del caches
        CausalSelfAttention.grouped_attention = original
        out["full_step"].append(res)
        print(f"{G:>3} {T:>8} | " + " ".join(f"{res[c + '_ms']:>10.2f}" for c in cols))
        if device == "mps":
            torch.mps.empty_cache()
    del model

# ---------------------------------------------------------------- 1. fixed vs growing shapes
print("\n2. Attention kernel alone: ms per call at a fixed shape vs a growing shape (new shape every call)")
print(f"{'G':>3} {'context':>8} | {'current fixed':>13} {'current grow':>13} | {'SDPA-gqa fixed':>14} {'SDPA-gqa grow':>14} | {'repeat+SDPA grow':>16}")
variants = {"current": CausalSelfAttention.grouped_attention, "sdpa_repeat": sdpa_repeat}
if HAS_GQA:
    variants["sdpa_gqa"] = sdpa_gqa
for T in CONTEXTS:
    for G in GS:
        kbuf = torch.randn(B, G, MAX_LEN, HD, device=device); vbuf = torch.randn_like(kbuf)
        q = torch.randn(B, 1, H * HD, device=device).view(B, 1, H, HD).transpose(1, 2)   # same layout as the model
        res = {"n_kv_head": G, "context": T}
        for vi, (name, f) in enumerate(variants.items()):
            # each variant gets its own range of fresh lengths, so no variant reuses another's shapes
            base = T + 200 + vi * (N_CALLS + 10)   # beyond every length section 1 decoded
            res[f"{name}_fixed_ms"] = 1e3 * timed(lambda i: f(q, kbuf[:, :, :T], vbuf[:, :, :T]), N_CALLS)
            res[f"{name}_grow_ms"] = 1e3 * timed(lambda i: f(q, kbuf[:, :, :base + i + 5], vbuf[:, :, :base + i + 5]), N_CALLS)
        out["attention"].append(res)
        g = lambda k_: f"{res[k_]:>13.3f}" if k_ in res else f"{'n/a':>13}"
        print(f"{G:>3} {T:>8} | {g('current_fixed_ms')} {g('current_grow_ms')} | {g('sdpa_gqa_fixed_ms'):>14} {g('sdpa_gqa_grow_ms'):>14} | {g('sdpa_repeat_grow_ms'):>16}")
        del kbuf, vbuf

# ---------------------------------------------------------------- 2. pieces of the current path
print("\n3. Pieces of the current attention path at a fixed shape (ms per call)")
print(f"{'G':>3} {'context':>8} | {'cache write':>11} {'q reshape':>10} {'Q·Kᵀ':>8} {'softmax':>8} {'A·V':>8}")
for T in CONTEXTS:
    for G in GS:
        r = H // G
        kbuf = torch.randn(B, G, MAX_LEN, HD, device=device); vbuf = torch.randn_like(kbuf)
        q = torch.randn(B, 1, H * HD, device=device).view(B, 1, H, HD).transpose(1, 2)
        knew = torch.randn(B, G, 1, HD, device=device)
        k, v = kbuf[:, :, :T], vbuf[:, :, :T]
        qg = q.reshape(B, G, r, HD)
        S = qg @ k.transpose(-2, -1) / math.sqrt(HD)
        A = F.softmax(S, -1)

        def write(i):
            kbuf[:, :, T:T + 1] = knew
            vbuf[:, :, T:T + 1] = knew
        res = {"n_kv_head": G, "context": T,
               "write_ms": 1e3 * timed(write, N_CALLS),
               "reshape_ms": 1e3 * timed(lambda i: q.reshape(B, G, r, HD), N_CALLS),
               "qk_ms": 1e3 * timed(lambda i: qg @ k.transpose(-2, -1), N_CALLS),
               "softmax_ms": 1e3 * timed(lambda i: F.softmax(S, -1), N_CALLS),
               "av_ms": 1e3 * timed(lambda i: A @ v, N_CALLS)}
        out["parts"].append(res)
        print(f"{G:>3} {T:>8} | {res['write_ms']:>11.3f} {res['reshape_ms']:>10.3f} {res['qk_ms']:>8.3f} {res['softmax_ms']:>8.3f} {res['av_ms']:>8.3f}")
        del kbuf, vbuf

Path("results").mkdir(exist_ok=True)
path = Path("results/profile.json" if not args.quick else "results/profile_quick.json")
path.write_text(json.dumps(out, indent=1))
print(f"\nSaved {path}")
