"""Does the MPS per-shape penalty depend on what the process did before? (follow-up to probe_shapes.py)

In fresh processes, a new attention shape costs about 2 ms for MQA and MHA alike. MQA's much larger
penalty (4.5-8 ms) only appeared when MQA was measured late in a long-running process. This script
tests that directly. Each condition runs in its own fresh Python process, repeated 3 times:

  fresh            measure the target configuration first, in a new process
  after_shapes     first run 900 new attention shapes for the OTHER three configurations (small memory),
                   then measure the target
  after_memory     first allocate ~3 GB on the GPU and keep it (no new attention shapes), then measure
  after_both       the benchmark's situation: a large model, KV caches and many shapes, then measure

Targets: MQA (G=1) and MHA (G=8), to see whether any slowdown is specific to MQA.
Each measurement: 100 new cache lengths, timed one call at a time (synchronised) and 100 more timed
back to back (pipelined, as in the benchmark).

Usage:  python probe_history.py          (about 2-3 minutes on an M4 Max)
        python probe_history.py --quick
"""
import argparse
import json
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import torch

B, H, HD = 16, 8, 64


def dev():
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def sync(d):
    if d == "mps":
        torch.mps.synchronize()
    elif d == "cuda":
        torch.cuda.synchronize()


def attention_inputs(G, max_len, d):
    kbuf = torch.randn(B, G, max_len, HD, device=d); vbuf = torch.randn_like(kbuf)
    q = torch.randn(B, 1, H * HD, device=d).view(B, 1, H, HD).transpose(1, 2)
    return q, kbuf, vbuf


def grow(G, lengths, d, pipelined=False):
    """Call our grouped attention once at each new length; return ms per call."""
    from model import CausalSelfAttention
    attn = CausalSelfAttention.grouped_attention
    q, kbuf, vbuf = attention_inputs(G, max(lengths) + 8, d)
    if pipelined:
        sync(d); t0 = time.perf_counter()
        for t in lengths:
            attn(q, kbuf[:, :, :t], vbuf[:, :, :t])
        sync(d)
        return [1e3 * (time.perf_counter() - t0) / len(lengths)]
    out = []
    for t in lengths:
        sync(d); t0 = time.perf_counter(); attn(q, kbuf[:, :, :t], vbuf[:, :, :t]); sync(d)
        out.append(1e3 * (time.perf_counter() - t0))
    return out


def run_condition(cond, target, quick, d):
    others = [g for g in (8, 4, 2, 1) if g != target]
    n_prior = 300 if not quick else 20
    keep = []
    if cond in ("after_shapes", "after_both"):
        for i, G in enumerate(others):                          # 900 new shapes, lengths 100..999
            grow(G, list(range(100 + i * n_prior, 100 + (i + 1) * n_prior)), d)
    if cond in ("after_memory", "after_both"):
        gb = 3 if not quick else 0.05
        keep.append(torch.ones(int(gb * 2**30 / 4), device=d))   # ~3 GB held for the rest of the run
    if cond == "after_both":                                    # a benchmark-sized model with KV caches
        from model import GPT, GPTConfig
        m = GPT(GPTConfig(vocab_size=65, block_size=2403, n_layer=8 if not quick else 2, n_embd=512 if not quick else 128,
                          n_head=8, n_kv_head=8)).to(d).eval()
        caches = m.new_caches(B, 2403)
        with torch.no_grad():
            logits, _ = m(torch.randint(0, 65, (B, 256), device=d), caches=caches)
            for _ in range(20):
                logits, _ = m(logits[:, -1:].argmax(-1), caches=caches)
        keep += [m, caches]
    n = 100 if not quick else 10
    synced = grow(target, list(range(1200, 1200 + n)), d)
    piped = grow(target, list(range(1400, 1400 + n)), d, pipelined=True)
    return {"condition": cond, "target": target, "synced_median_ms": st.median(synced), "pipelined_ms_per_call": piped[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--child", nargs=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    d = dev()
    if a.child:
        res = run_condition(a.child[0], int(a.child[1]), a.quick, d)
        Path(a.out).write_text(json.dumps(res))
        return
    print(f"device={d}  torch={torch.__version__}")
    conds = ["fresh", "after_shapes", "after_memory", "after_both"]
    reps = 3 if not a.quick else 1
    Path("results").mkdir(exist_ok=True)
    tmp = Path("results/_probe_history_tmp.json")
    rows = []
    t_start = time.time()
    for rep in range(reps):
        for target in (1, 8):
            for cond in conds:
                cmd = [sys.executable, __file__, "--child", cond, str(target), "--out", str(tmp)] + (["--quick"] if a.quick else [])
                subprocess.run(cmd, check=True)
                r = json.loads(tmp.read_text()); r["rep"] = rep; rows.append(r)
                print(f"rep {rep} {'MQA' if target == 1 else 'MHA'} {cond:<13} synced {r['synced_median_ms']:5.2f} ms | "
                      f"pipelined {r['pipelined_ms_per_call']:5.2f} ms/call   ({time.time() - t_start:.0f}s)", flush=True)
    tmp.write_text("")
    path = Path("results/probe_history.json" if not a.quick else "results/probe_history_quick.json")
    path.write_text(json.dumps({"meta": {"device": d, "torch": torch.__version__}, "rows": rows}, indent=1))

    print("\nMedian over repeats (ms per call at a new shape):")
    print(f"{'condition':<14} | {'MQA synced':>10} {'MQA piped':>10} | {'MHA synced':>10} {'MHA piped':>10}")
    for cond in conds:
        def m(t, k):
            return st.median([r[k] for r in rows if r["condition"] == cond and r["target"] == t])
        print(f"{cond:<14} | {m(1, 'synced_median_ms'):>10.2f} {m(1, 'pipelined_ms_per_call'):>10.2f} | "
              f"{m(8, 'synced_median_ms'):>10.2f} {m(8, 'pipelined_ms_per_call'):>10.2f}")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
