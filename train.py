"""Step 4: training loop with evaluation and sampling.

Examples
    python train.py                                   # default MHA model
    python train.py --n_kv_head 2 --max_iters 3000    # GQA with 2 key/value heads
    python train.py --device cpu --max_iters 200      # quick smoke test

Everything is also importable: `from train import TrainConfig, train` (step 5 uses this).
"""
import argparse
import json
import math
import resource
import sys
import time
from dataclasses import dataclass, asdict, fields
from pathlib import Path

import torch

from data import load_data, get_batch
from model import GPT, GPTConfig


@dataclass
class TrainConfig:
    # model
    n_layer: int = 4
    n_head: int = 8
    n_kv_head: int = 8
    n_embd: int = 128
    block_size: int = 128
    dropout: float = 0.0
    # optimisation
    batch_size: int = 32
    max_iters: int = 2000
    lr: float = 3e-3              # peak learning rate
    min_lr: float = 3e-4          # cosine decay floor (lr / 10)
    warmup_iters: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.99
    grad_clip: float = 1.0
    # evaluation
    eval_interval: int = 250
    eval_iters: int = 40          # batches per loss estimate
    eval_seed: int = 0            # fixed, so every run is evaluated on the SAME batches
    # system
    device: str = "auto"
    seed: int = 1337
    out_dir: str = "runs"
    run_name: str = ""
    save_checkpoint: bool = True
    verbose: bool = True


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str):
    """Wait for queued GPU work to finish, so timings measure real compute."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def device_memory_bytes(device: str) -> int:
    """Memory currently held by tensors on the device (CPU: peak process RSS)."""
    if device == "cuda":
        return torch.cuda.memory_allocated()
    if device == "mps":
        return torch.mps.current_allocated_memory()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024   # macOS reports bytes, Linux KiB


def lr_at(it: int, cfg: TrainConfig) -> float:
    """Linear warmup to cfg.lr, then cosine decay to cfg.min_lr at max_iters."""
    if it < cfg.warmup_iters:
        return cfg.lr * (it + 1) / cfg.warmup_iters
    progress = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * min(progress, 1.0)))


def configure_optimizer(model: GPT, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices (≥2-D: linear weights, embeddings) but not on
    vectors (LayerNorm gains, biases), which set scales/offsets rather than store features."""
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))


@torch.no_grad()
def estimate_loss(model: GPT, data: torch.Tensor, cfg: TrainConfig, device: str):
    """Mean loss over cfg.eval_iters fixed random batches, and its standard error."""
    model.eval()
    gen = torch.Generator().manual_seed(cfg.eval_seed)
    losses = torch.empty(cfg.eval_iters)
    for i in range(cfg.eval_iters):
        x, y = get_batch(data, cfg.block_size, cfg.batch_size, gen=gen)
        _, loss = model(x.to(device), y.to(device))
        losses[i] = loss.item()
    model.train()
    return losses.mean().item(), (losses.std() / math.sqrt(cfg.eval_iters)).item()


@torch.no_grad()
def full_val_loss(model: GPT, data: torch.Tensor, block_size: int, device: str, batch: int = 64) -> float:
    """Exact loss over the whole split: every token predicted once, in non-overlapping windows."""
    model.eval()
    n = (len(data) - 1) // block_size
    x_all = data[: n * block_size].view(n, block_size)
    y_all = data[1 : n * block_size + 1].view(n, block_size)
    total = 0.0
    for i in range(0, n, batch):
        _, loss = model(x_all[i:i + batch].to(device), y_all[i:i + batch].to(device))
        total += loss.item() * x_all[i:i + batch].numel()
    model.train()
    return total / x_all.numel()


def train(cfg: TrainConfig, model: GPT | None = None):
    """Train a GPT and return (model, results dict). Results are also written to out_dir."""
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    tok, train_data, val_data = load_data()

    mcfg = GPTConfig(vocab_size=tok.vocab_size, block_size=cfg.block_size, n_layer=cfg.n_layer,
                     n_head=cfg.n_head, n_kv_head=cfg.n_kv_head, n_embd=cfg.n_embd, dropout=cfg.dropout)
    model = (model or GPT(mcfg)).to(device)
    opt = configure_optimizer(model, cfg)
    name = cfg.run_name or f"L{cfg.n_layer}_C{cfg.n_embd}_H{cfg.n_head}_G{cfg.n_kv_head}_s{cfg.seed}"
    log = lambda *a: print(*a, flush=True) if cfg.verbose else None
    log(f"[{name}] device={device}  params={model.num_params():,}  tokens/step={cfg.batch_size * cfg.block_size:,}")

    # A dedicated generator for training batches: runs with the same seed see the SAME sequence of
    # batches whatever the architecture (model init consumes the global RNG differently per config).
    data_gen = torch.Generator().manual_seed(cfg.seed + 10_000)
    hist = {"iter": [], "train_loss": [], "train_se": [], "val_loss": [], "val_se": [], "lr": [],
            "step_loss": [], "grad_norm": []}
    train_time, tokens_seen, peak_mem = 0.0, 0, 0
    for it in range(cfg.max_iters + 1):
        if it % cfg.eval_interval == 0 or it == cfg.max_iters:
            tr, tr_se = estimate_loss(model, train_data, cfg, device)
            va, va_se = estimate_loss(model, val_data, cfg, device)
            for k, v in zip(["iter", "train_loss", "train_se", "val_loss", "val_se", "lr"],
                            [it, tr, tr_se, va, va_se, lr_at(it, cfg)]):
                hist[k].append(v)
            tps = tokens_seen / train_time if train_time else 0
            log(f"iter {it:>5} | train {tr:.4f} ± {tr_se:.4f} | val {va:.4f} ± {va_se:.4f} | "
                f"lr {lr_at(it, cfg):.2e} | {tps:,.0f} tok/s")
        if it == cfg.max_iters:
            break

        for g in opt.param_groups:                      # set this step's learning rate
            g["lr"] = lr_at(it, cfg)
        x, y = get_batch(train_data, cfg.block_size, cfg.batch_size, gen=data_gen)
        x, y = x.to(device), y.to(device)

        sync(device); t0 = time.perf_counter()
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sync(device); train_time += time.perf_counter() - t0
        tokens_seen += x.numel()
        peak_mem = max(peak_mem, device_memory_bytes(device))
        hist["step_loss"].append(loss.item()); hist["grad_norm"].append(gnorm.item())

    results = {
        "name": name, "config": asdict(cfg), "device": device, "params": model.num_params(),
        "final_val_loss_full": full_val_loss(model, val_data, cfg.block_size, device),
        "train_time_s": train_time, "tokens_per_s": tokens_seen / train_time,
        "peak_memory_bytes": peak_mem, "history": hist,
    }
    log(f"[{name}] full val loss {results['final_val_loss_full']:.4f} | "
        f"{results['tokens_per_s']:,.0f} tok/s | train time {train_time:.0f}s")

    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(results, indent=1))
    if cfg.save_checkpoint:
        torch.save({"model": model.state_dict(), "model_config": asdict(mcfg), "train_config": asdict(cfg)},
                   out / f"{name}.pt")
    return model, results


def load_checkpoint(path, device: str = "cpu") -> GPT:
    ckpt = torch.load(path, map_location=device)
    model = GPT(GPTConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(TrainConfig):
        if f.type is bool or f.type == "bool":
            p.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    cfg = TrainConfig(**vars(p.parse_args()))
    model, res = train(cfg)

    tok, _, _ = load_data()
    device = res["device"]
    start = torch.tensor([tok.encode("\n")], device=device)
    g = torch.Generator(device=device).manual_seed(0) if device != "mps" else None
    model.eval()
    print("\n--- sample (temperature 0.8) ---")
    print(tok.decode(model.generate(start, 400, temperature=0.8, generator=g)[0].tolist()))
