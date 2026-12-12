"""Probe what triggers the per-shape overhead of grouped attention on MPS (follow-up to profile_decode.py).

Each part runs in its own fresh Python process, so no part can benefit from kernels that another
part has already prepared for the same shapes.

  fullmodel  Repeat experiment.py's unbucketed benchmark order (contexts 128 -> 512 -> 1024 -> 2048)
             for MQA and MHA, timing EVERY decoding step on its own: are the slow ranges made of
             uniformly slow steps, or of occasional spikes?
  sweep      Attention alone at every cache length Tk = 64..2304, MQA and MHA: the first call at each
             new Tk and an immediate second call at the same Tk. Does the cost depend on Tk's value?
  ops        Which operation pays: Q·Kᵀ, softmax or A·V (first call at each new Tk)?
  dims       Matmul alone, (N, M, 64) @ (N, 64, Tk): which dimension drives the cost, the number of
             query rows M per group, the batch count N, or the key layout (slice of a larger buffer
             vs a fresh contiguous tensor)?

Usage:  python probe_shapes.py           (about 2 minutes on an M4 Max)
        python probe_shapes.py --quick   (smoke test)
Writes results/probe.json and prints summary tables.
"""
import argparse
import json
import math
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

B, H, HD = 16, 8, 64


def device():
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def timed_ms(fn, dev):
    """One call, synchronised before and after: includes any CPU-side preparation for a new shape."""
    sync(dev); t0 = time.perf_counter(); fn(); sync(dev)
    return 1e3 * (time.perf_counter() - t0)


# --------------------------------------------------------------------------- parts (each in its own process)
def part_fullmodel(quick, dev):
    from model import GPT, GPTConfig
    contexts = [128, 512, 1024, 2048] if not quick else [16, 48]
    steps = 100 if not quick else 10
    L, C = (8, 512) if not quick else (2, 128)
    out = []
    for G in (1, 8):
        torch.manual_seed(0)
        cfg = GPTConfig(vocab_size=65, block_size=max(contexts) + steps + 8, n_layer=L, n_embd=C, n_head=H, n_kv_head=G)
        model = GPT(cfg).to(dev).eval()
        for P in contexts:
            caches = model.new_caches(B, cfg.block_size)
            with torch.no_grad():
                logits, _ = model(torch.randint(0, 65, (B, P), device=dev), caches=caches)
                for s in range(steps):
                    tok = logits[:, -1:].argmax(-1)
                    box = {}
                    ms = timed_ms(lambda: box.__setitem__("l", model(tok, caches=caches)[0]), dev)
                    logits = box["l"]
                    out.append({"n_kv_head": G, "context": P, "Tk": P + s + 1, "ms": ms})
            del caches
    return out


def part_sweep(quick, dev):
    from model import CausalSelfAttention
    attn = CausalSelfAttention.grouped_attention
    lo, hi = (64, 2304) if not quick else (16, 80)
    out = []
    for G in (1, 8):
        kbuf = torch.randn(B, G, hi + 8, HD, device=dev); vbuf = torch.randn_like(kbuf)
        q = torch.randn(B, 1, H * HD, device=dev).view(B, 1, H, HD).transpose(1, 2)
        for Tk in range(lo, hi + 1):
            k, v = kbuf[:, :, :Tk], vbuf[:, :, :Tk]
            first = timed_ms(lambda: attn(q, k, v), dev)
            second = timed_ms(lambda: attn(q, k, v), dev)
            out.append({"n_kv_head": G, "Tk": Tk, "first_ms": first, "second_ms": second})
    return out


def part_ops(quick, dev):
    rng = range(1200, 1300) if not quick else range(40, 50)
    out = []
    for G in (8, 4, 2, 1):
        r = H // G
        kbuf = torch.randn(B, G, max(rng) + 8, HD, device=dev); vbuf = torch.randn_like(kbuf)
        q = torch.randn(B, 1, H * HD, device=dev).view(B, 1, H, HD).transpose(1, 2)
        qg = q.reshape(B, G, r, HD)
        for Tk in rng:
            k, v = kbuf[:, :, :Tk], vbuf[:, :, :Tk]
            box = {}
            t_qk = timed_ms(lambda: box.__setitem__("S", qg @ k.transpose(-2, -1) / math.sqrt(HD)), dev)
            t_sm = timed_ms(lambda: box.__setitem__("A", F.softmax(box["S"], dim=-1)), dev)
            t_av = timed_ms(lambda: box.__setitem__("y", box["A"] @ v), dev)
            out.append({"n_kv_head": G, "Tk": Tk, "qk_ms": t_qk, "softmax_ms": t_sm, "av_ms": t_av})
    return out


def part_dims(quick, dev):
    rng = list(range(1000, 1060)) if not quick else list(range(30, 36))
    maxlen = max(rng) + 8
    out = []
    for N in (16, 64, 128):
        for M in (1, 2, 4, 8, 16):
            a = torch.randn(N, M, HD, device=dev)
            kbuf = torch.randn(N, maxlen, HD, device=dev)
            for Tk in rng:
                kT = kbuf[:, :Tk].transpose(-2, -1)                    # slice of a larger buffer, as in the KV cache
                out.append({"N": N, "M": M, "layout": "buffer slice", "Tk": Tk, "ms": timed_ms(lambda: a @ kT, dev)})
    for M in (1, 8):                                                   # same shapes, fresh contiguous keys
        a = torch.randn(16, M, HD, device=dev)
        for Tk in [t + 100 for t in rng]:
            kT = torch.randn(16, Tk, HD, device=dev).transpose(-2, -1)
            out.append({"N": 16, "M": M, "layout": "contiguous", "Tk": Tk, "ms": timed_ms(lambda: a @ kT, dev)})
    return out


PARTS = {"fullmodel": part_fullmodel, "sweep": part_sweep, "ops": part_ops, "dims": part_dims}


# --------------------------------------------------------------------------- driver and summary
def med(xs):
    return st.median(xs) if xs else float("nan")


def summarise(R, slow_ms):
    print("\n=== 1. Full model, every decoding step timed (unbucketed cache, benchmark order) ===")
    print(f"{'G':>3} {'context':>8} {'median ms':>10} {'p90 ms':>8} {'slow steps':>11}")
    fm = R["fullmodel"]
    for G in (1, 8):
        for P in sorted({r["context"] for r in fm}):
            xs = sorted(r["ms"] for r in fm if r["n_kv_head"] == G and r["context"] == P)
            thr = slow_ms["step"]
            print(f"{G:>3} {P:>8} {med(xs):>10.2f} {xs[int(0.9 * (len(xs) - 1))]:>8.2f} {sum(x > thr for x in xs):>5}/{len(xs):<5}")

    print("\n=== 2. Attention alone at every Tk: first call at a new Tk vs second call at the same Tk ===")
    sw = R["sweep"]
    edges = sorted({(r["Tk"] // 128) * 128 for r in sw})
    print(f"{'Tk range':>13} | {'MQA first':>9} {'MQA 2nd':>8} {'MQA slow':>9} | {'MHA first':>9} {'MHA 2nd':>8}")
    for e in edges:
        def sel(G, key):
            return [r[key] for r in sw if r["n_kv_head"] == G and e <= r["Tk"] < e + 128]
        f1, s1, f8, s8 = sel(1, "first_ms"), sel(1, "second_ms"), sel(8, "first_ms"), sel(8, "second_ms")
        print(f"{e:>5}-{e + 127:<7} | {med(f1):>9.2f} {med(s1):>8.2f} {sum(x > slow_ms['attn'] for x in f1):>4}/{len(f1):<4} | {med(f8):>9.2f} {med(s8):>8.2f}")
    print("\nMQA first-call cost by Tk modulo m (median ms per residue class):")
    for m in (2, 4, 8, 16, 32):
        cls = [med([r["first_ms"] for r in sw if r["n_kv_head"] == 1 and r["Tk"] % m == c]) for c in range(m)]
        print(f"  mod {m:>2}: " + " ".join(f"{x:.1f}" for x in cls))

    print("\n=== 3. Which operation pays (median ms of the first call at each new Tk) ===")
    for G in (8, 4, 2, 1):
        rs = [r for r in R["ops"] if r["n_kv_head"] == G]
        print(f"G={G}:  Q·Kᵀ {med([r['qk_ms'] for r in rs]):.2f}   softmax {med([r['softmax_ms'] for r in rs]):.2f}   A·V {med([r['av_ms'] for r in rs]):.2f}")

    print("\n=== 4. Matmul (N, M, 64) @ (N, 64, Tk): median ms of the first call at each new Tk ===")
    dm = R["dims"]
    Ms = sorted({r["M"] for r in dm})
    print(f"{'N (batch)':>10} | " + " ".join(f"{'M=' + str(m):>7}" for m in Ms))
    for N in sorted({r["N"] for r in dm}):
        print(f"{N:>10} | " + " ".join(f"{med([r['ms'] for r in dm if r['N'] == N and r['M'] == m and r['layout'] == 'buffer slice']):>7.2f}" for m in Ms))
    for M in (1, 8):
        a = med([r["ms"] for r in dm if r["N"] == 16 and r["M"] == M and r["layout"] == "buffer slice"])
        b = med([r["ms"] for r in dm if r["N"] == 16 and r["M"] == M and r["layout"] == "contiguous"])
        print(f"N=16, M={M}: slice of a larger buffer {a:.2f} ms vs fresh contiguous keys {b:.2f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--part", choices=list(PARTS))
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = device()
    if a.part:                                      # child process: run one part, write its JSON
        res = PARTS[a.part](a.quick, dev)
        Path(a.out).write_text(json.dumps(res))
        return
    print(f"device={dev}  torch={torch.__version__}")
    tmp = Path("results"); tmp.mkdir(exist_ok=True)
    R = {"meta": {"device": dev, "torch": torch.__version__, "B": B, "H": H, "head_dim": HD}}
    for name in PARTS:
        t0 = time.time()
        f = tmp / f"_probe_{name}.json"
        cmd = [sys.executable, __file__, "--part", name, "--out", str(f)] + (["--quick"] if a.quick else [])
        subprocess.run(cmd, check=True)
        R[name] = json.loads(f.read_text())
        f.write_text("")                            # emptied rather than deleted (deleting may not be allowed)
        print(f"part '{name}' done in {time.time() - t0:.0f}s", flush=True)
    path = tmp / ("probe.json" if not a.quick else "probe_quick.json")
    path.write_text(json.dumps(R))
    summarise(R, {"step": 5.0, "attn": 2.5} if dev == "mps" else {"step": 1e9, "attn": 1e9})
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
