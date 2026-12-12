"""Step 5: multi-head (MHA) vs grouped-query (GQA) vs multi-query (MQA) attention.

Part 1, quality:   train the step-4 model with n_kv_head in {8, 4, 2, 1}, several seeds each.
                   Runs with the same seed see identical training batches and evaluation batches,
                   so differences between configurations can be compared seed by seed.
Part 2, inference: KV-cache size and decoding speed for a larger, *untrained* model at several
                   context lengths. (Speed and memory depend on the architecture, not the weights.)

Usage
    python experiment.py              # full experiment; results in results/experiment.json
    python experiment.py --quick      # tiny smoke test (about a minute, any machine)
    python experiment.py --part inference
Finished quality runs are saved one by one and skipped on re-runs, so it is safe to interrupt.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch

from model import GPT, GPTConfig
from train import TrainConfig, train, pick_device, sync, device_memory_bytes


def fmt_time(s: float) -> str:
    return f"{int(s // 60)}m{int(s % 60):02d}s"


def summarise(res: dict) -> dict:
    c, h = res["config"], res["history"]
    return {"name": res["name"], "n_kv_head": c["n_kv_head"], "seed": c["seed"], "params": res["params"],
            "val_loss_full": res["final_val_loss_full"], "val_loss_est": h["val_loss"][-1],
            "train_loss_est": h["train_loss"][-1], "train_time_s": res["train_time_s"],
            "tokens_per_s": res["tokens_per_s"], "peak_memory_bytes": res["peak_memory_bytes"],
            "device": res["device"], "curve_iter": h["iter"], "curve_val": h["val_loss"], "curve_train": h["train_loss"]}


def run_quality(args, device: str) -> list[dict]:
    out = Path(args.out_dir) / "quality"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, g) for s in args.seeds for g in args.kv]          # seeds outermost: each seed completes a full comparison
    runs, t_start, n_trained = [], time.time(), 0
    for i, (seed, G) in enumerate(jobs, 1):
        name = f"G{G}_s{seed}"
        path = out / f"{name}.json"
        if path.exists() and not args.force:
            res = json.loads(path.read_text())
            print(f"[{i}/{len(jobs)}] {name}: already done (val {res['final_val_loss_full']:.4f}), skipping")
        else:
            cfg = TrainConfig(n_kv_head=G, seed=seed, max_iters=args.iters, eval_interval=args.eval_interval,
                              eval_iters=args.eval_iters, device=device, out_dir=str(out), run_name=name,
                              save_checkpoint=False, verbose=args.verbose)
            t0 = time.time()
            _, res = train(cfg)
            n_trained += 1
            per_run = (time.time() - t_start) / n_trained
            left = per_run * sum(1 for s_, g_ in jobs[i:] if not (out / f"G{g_}_s{s_}.json").exists())
            print(f"[{i}/{len(jobs)}] {name}: val {res['final_val_loss_full']:.4f} | "
                  f"{res['tokens_per_s']:,.0f} tok/s | {fmt_time(time.time() - t0)} | about {fmt_time(left)} left", flush=True)
        runs.append(summarise(res))
        if device == "mps":
            torch.mps.empty_cache()
    return runs


@torch.no_grad()
def run_inference(args, device: str) -> list[dict]:
    dtype = getattr(torch, args.dtype)
    rows = []
    max_ctx = max(args.contexts) + args.warmup + args.reps * args.new_tokens + 256
    for G, variant in [(G, v) for G in args.kv for v in args.cache]:
        bucket = None if variant == "unbucketed" else int(variant.removeprefix("bucket"))
        cfg = GPTConfig(vocab_size=65, block_size=max_ctx, n_layer=args.inf_layers, n_embd=args.inf_embd,
                        n_head=8, n_kv_head=G)
        torch.manual_seed(0)
        model = GPT(cfg).to(device=device, dtype=dtype).eval()
        weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        for P in args.contexts:
            B = args.batch
            idx = torch.randint(0, 65, (B, P), device=device)
            sync(device); mem0 = device_memory_bytes(device)
            caches = model.new_caches(B, max_ctx, bucket=bucket)
            sync(device); mem_cache = device_memory_bytes(device) - mem0

            sync(device); t0 = time.perf_counter()
            logits, _ = model(idx, caches=caches)                       # prefill
            sync(device); prefill_s = time.perf_counter() - t0
            for _ in range(args.warmup):                                   # warm-up decode steps
                logits, _ = model(logits[:, -1:].argmax(-1), caches=caches)

            times = []
            for _ in range(args.reps):
                sync(device); t0 = time.perf_counter()
                for _ in range(args.new_tokens):
                    logits, _ = model(logits[:, -1:].argmax(-1), caches=caches)
                sync(device); times.append((time.perf_counter() - t0) / args.new_tokens)
            step_s = sorted(times)[len(times) // 2]                      # median over repetitions
            ctx_mid = P + args.warmup + args.reps * args.new_tokens // 2  # average context during timing
            elt = torch.tensor([], dtype=dtype).element_size()
            row = {"n_kv_head": G, "cache": variant, "context": P, "batch": B, "ms_per_step": 1e3 * step_s,
                   "tokens_per_s": B / step_s, "prefill_s": prefill_s,
                   "kv_bytes_at_context": 2 * cfg.n_layer * G * cfg.head_dim * ctx_mid * B * elt,
                   "kv_bytes_allocated": sum(c.nbytes for c in caches),
                   "kv_bytes_measured": mem_cache if device != "cpu" else None,
                   "weight_bytes": weight_bytes, "n_layer": cfg.n_layer, "n_embd": cfg.n_embd,
                   "n_head": cfg.n_head, "head_dim": cfg.head_dim, "dtype": args.dtype}
            rows.append(row)
            print(f"G={G} {variant:<10} context={P:>5} batch={B}: {row['ms_per_step']:7.2f} ms/step  "
                  f"{row['tokens_per_s']:>9,.0f} tok/s  KV cache {row['kv_bytes_at_context'] / 2**20:8.1f} MiB  "
                  f"(weights {weight_bytes / 2**20:.0f} MiB)", flush=True)
            del caches, logits
            if device == "mps":
                torch.mps.empty_cache()
        del model
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=["all", "quality", "inference"], default="all")
    p.add_argument("--quick", action="store_true", help="tiny settings for a smoke test")
    p.add_argument("--device", default="auto")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--force", action="store_true", help="re-run quality runs that already have results")
    p.add_argument("--verbose", action="store_true", help="print every evaluation during training")
    # quality
    p.add_argument("--kv", type=int, nargs="+", default=[8, 4, 2, 1])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=40)
    # inference
    p.add_argument("--inf_layers", type=int, default=8)
    p.add_argument("--inf_embd", type=int, default=512)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--contexts", type=int, nargs="+", default=[128, 512, 1024, 2048])
    p.add_argument("--new_tokens", type=int, default=32)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--warmup", type=int, default=3, help="decode steps before timing")
    p.add_argument("--cache", nargs="+", default=["unbucketed", "bucket128"],
                   help="KV cache variants: 'unbucketed' (shapes change every step) and/or 'bucketN'")
    args = p.parse_args()
    if args.quick:
        args.kv, args.seeds, args.iters, args.eval_interval, args.eval_iters = [8, 1], [0], 60, 30, 5
        args.inf_layers, args.inf_embd, args.batch, args.contexts = 2, 128, 4, [32, 96]
        args.new_tokens, args.reps, args.cache = 8, 2, ["unbucketed", "bucket16"]
        args.out_dir = args.out_dir + "_quick"

    device = pick_device(args.device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "experiment.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results["meta"] = {"device": device, "torch": torch.__version__, "machine": platform.machine(), "args": vars(args)}
    print(f"device={device}  torch={torch.__version__}  part={args.part}")

    t0 = time.time()
    if args.part in ("all", "quality"):
        print("\n=== Part 1: quality ===")
        results["quality"] = run_quality(args, device)
        path.write_text(json.dumps(results, indent=1))
    if args.part in ("all", "inference"):
        print("\n=== Part 2: inference (KV cache and decoding speed) ===")
        if "inference" in results and not any("cache" in r for r in results["inference"]):
            results["inference_v1"] = results["inference"]      # keep the first (pre-profiling) benchmark
        results["inference"] = run_inference(args, device)
        path.write_text(json.dumps(results, indent=1))
    print(f"\nDone in {fmt_time(time.time() - t0)}. Results: {path}")

    if "quality" in results:
        print("\nFinal validation loss by n_kv_head (mean ± std over seeds):")
        for G in sorted({r["n_kv_head"] for r in results["quality"]}, reverse=True):
            v = torch.tensor([r["val_loss_full"] for r in results["quality"] if r["n_kv_head"] == G])
            sd = v.std().item() if len(v) > 1 else float("nan")
            print(f"  G={G}: {v.mean():.4f} ± {sd:.4f}  (n={len(v)})")


if __name__ == "__main__":
    main()
