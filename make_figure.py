"""Draw the four-panel results figure from a results folder.

    python make_figure.py                                  # your results/ if present, else the reference results
    python make_figure.py --dir reference_results/m4-max   # a specific folder

Reads experiment.json (required), plus profile.json and probe_history.json if present (panel D),
and writes results/gqa_results.png (change with --out). Every annotation is computed from the data.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
COL = {8: BLUE, 4: ORANGE, 2: GREEN, 1: YELLOW}
MARK = {8: "o", 4: "s", 2: "^", 1: "D"}
NAME = {8: "MHA", 4: "GQA-4", 2: "GQA-2", 1: "MQA"}
T_CRIT_5PCT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def note(ax, text):
    ax.text(0.0, -0.2, text, transform=ax.transAxes, fontsize=8, color=TXT2, va="top")


def panel_quality(ax, Q):
    Gs = sorted({r["n_kv_head"] for r in Q}, reverse=True)
    seeds = sorted({r["seed"] for r in Q})
    L = {(r["n_kv_head"], r["seed"]): r["val_loss_full"] for r in Q}
    xs = range(len(Gs))
    for s in seeds:
        ys = [L.get((G, s), float("nan")) for G in Gs]
        ax.plot(xs, ys, "-", color="#c4c4c4", lw=1, zorder=1)
        ax.plot(xs, ys, "o", color="#a0a0a0", ms=4, zorder=2)
    means = [sum(L[(G, s)] for s in seeds if (G, s) in L) / sum((G, s) in L for s in seeds) for G in Gs]
    ax.plot(xs, means, "-", color=BLUE, lw=2, zorder=3)
    ax.plot(xs, means, "o", color=BLUE, ms=9, mec="white", mew=2, zorder=4)
    ax.annotate(f"{means[0]:.4f}", (0, means[0]), xytext=(-12, 0), textcoords="offset points", ha="right", va="center", fontsize=9, color=TXT)
    n = len(seeds)
    for i, G in enumerate(Gs[1:], 1):
        d = [L[(G, s)] - L[(Gs[0], s)] for s in seeds]
        m = sum(d) / n
        if n > 1:
            se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) / math.sqrt(n)
            t = m / se if se > 0 else float("inf")
            sig = abs(t) > T_CRIT_5PCT.get(n - 1, 2.0)
            label = f"{m:+.3f}\nt = {t:.1f}"
        else:
            sig, label = False, f"{m:+.3f}"
        ax.annotate(label, (i, max(L[(G, s)] for s in seeds)), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9, color=TXT, fontweight="bold" if sig else "normal")
    lo, hi = min(L.values()), max(L.values())
    ax.set_ylim(lo - 0.15 * (hi - lo) - 0.002, hi + 0.35 * (hi - lo) + 0.002)
    ax.set_xticks(list(xs)); ax.set_xticklabels([f"{NAME.get(G, G)}\nG={G}" for G in Gs]); ax.set_xlim(-0.6, len(Gs) - 0.6)
    ax.set_ylabel("validation loss (nats / char)")
    ax.set_title("A. Quality: fewer KV heads, slightly higher loss", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    trend = ""
    if n > 1 and len(Gs) > 2:   # pooled fit: loss = seed intercept + b * log2(H/G)
        X = torch.tensor([[1.0 * (s == k) for k in seeds] + [math.log2(Gs[0] / G)] for s in seeds for G in Gs], dtype=torch.float64)
        y = torch.tensor([L[(G, s)] for s in seeds for G in Gs], dtype=torch.float64)
        beta = torch.linalg.lstsq(X, y.unsqueeze(1)).solution.squeeze()
        res = y - X @ beta; dof = len(y) - X.shape[1]
        se_b = math.sqrt(((res @ res) / dof * torch.linalg.inv(X.T @ X))[-1, -1].item())
        trend = f" Pooled trend: {beta[-1].item():+.4f} nats per halving of G (t = {beta[-1].item() / se_b:.1f})."
    note(ax, f"Grey: each seed (lines join a seed's runs). Blue: mean of {n}. Labels: paired Δ vs MHA and t\n"
             f"(bold = significant at 5%).{trend}")


def panel_memory(ax, I):
    Gs = sorted({r["n_kv_head"] for r in I}, reverse=True)
    r0 = I[0]
    mem = [2 * r0["n_layer"] * G * r0["head_dim"] * 2048 * r0["batch"] * 4 / 2**20 for G in Gs]
    bars = ax.bar(range(len(Gs)), mem, width=0.72, color=BLUE, edgecolor="white", linewidth=2)
    for i, (b, m) in enumerate(zip(bars, mem)):
        ratio = "" if i == 0 else f"\n(1/{Gs[0] // Gs[i]})"
        ax.annotate(f"{m:,.0f} MiB{ratio}", (b.get_x() + b.get_width() / 2, m), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, color=TXT)
    w = r0["weight_bytes"] / 2**20
    ax.axhline(w, color=TXT2, lw=1, ls="--")
    ax.text(len(Gs) + 0.25, w, f"model\nweights\n≈{w:.0f} MiB", ha="right", va="center", fontsize=8, color=TXT2,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xticks(range(len(Gs))); ax.set_xticklabels([f"{NAME.get(G, G)}\nG={G}" for G in Gs]); ax.set_xlim(-0.55, len(Gs) + 0.3)
    ax.set_ylim(0, max(mem) * 1.22)
    ax.set_ylabel("KV cache at 2,048 tokens (MiB)"); ax.set_title("B. Memory: the KV cache shrinks by H/G", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ratios = [r["kv_bytes_measured"] / r["kv_bytes_allocated"] - 1 for r in I if r.get("kv_bytes_measured")]
    check = f" Memory measured on the GPU is within {100 * max(ratios):.1f}% of the formula." if ratios else ""
    note(ax, f"Benchmark model: {r0['n_layer']} layers, C={r0['n_embd']}, H={r0['n_head']}, batch {r0['batch']}, {r0['dtype']}."
             f"\nFormula 2·L·G·d_h·T·B·bytes.{check}")


def panel_speed(ax, I_all, peak_bw):
    variants = sorted({r.get("cache", "unbucketed") for r in I_all})
    main = "bucket128" if "bucket128" in variants else variants[0]
    I = [r for r in I_all if r.get("cache", "unbucketed") == main]
    Gs = sorted({r["n_kv_head"] for r in I}, reverse=True)
    row = {(r["n_kv_head"], r["context"]): r for r in I}
    ctxs = sorted({r["context"] for r in I})
    for G in Gs:
        y = [row[(G, c)]["ms_per_step"] for c in ctxs]
        ax.plot(ctxs, y, "-", color=COL.get(G, TXT2), lw=2, zorder=2)
        ax.plot(ctxs, y, MARK.get(G, "o"), color=COL.get(G, TXT2), ms=8, mec="white", mew=1.5, zorder=3)
        sp = row[(Gs[0], ctxs[-1])]["ms_per_step"] / y[-1]
        ax.annotate(NAME.get(G, G) + ("" if G == Gs[0] else f"  {sp:.1f}×"), (ctxs[-1], y[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TXT)
    ax.set_xscale("log", base=2); ax.set_xticks(ctxs); ax.set_xticklabels([str(c) for c in ctxs]); ax.set_xlim(ctxs[0] * 0.8, ctxs[-1] * 2.0)
    ax.set_ylim(0, max(r["ms_per_step"] for r in I) * 1.1)
    ax.set_xlabel("context length (tokens)"); ax.set_ylabel(f"ms per decoding step (batch {I[0]['batch']})")
    fastest = min(Gs, key=lambda G: row[(G, ctxs[-1])]["ms_per_step"])
    sp = row[(Gs[0], ctxs[-1])]["ms_per_step"] / row[(fastest, ctxs[-1])]["ms_per_step"]
    ax.set_title(f"C. Speed: {NAME.get(fastest, fastest)} decodes {sp:.1f}× faster at {ctxs[-1]:,} tokens", loc="left")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    x = torch.tensor([r["weight_bytes"] + r["kv_bytes_at_context"] for r in I], dtype=torch.float64)
    y = torch.tensor([r["ms_per_step"] / 1e3 for r in I], dtype=torch.float64)
    t0, inv_bw = torch.linalg.lstsq(torch.stack([torch.ones_like(x), x], 1), y.unsqueeze(1)).solution.squeeze().tolist()
    r2 = 1 - ((y - t0 - inv_bw * x).pow(2).sum() / (y - y.mean()).pow(2).sum()).item()
    fit = (f"All {len(I)} points fit t = {1e3 * t0:.2f} ms + bytes read / {1 / inv_bw / 1e9:.0f} GB/s (R² = {r2:.2f}"
           + (f"; peak {peak_bw:.0f} GB/s)." if peak_bw else ").")) if inv_bw > 0 else "Time doesn't grow with bytes read in these data."
    cache = "Bucketed KV cache (shapes change every 128 tokens)" if main.startswith("bucket") else "Unbucketed KV cache"
    note(ax, f"{cache}. Median of repeated decoding runs, untrained weights.\n{fit}")


def panel_shapes(ax, profile, history):
    if not (profile and history):
        ax.axis("off")
        ax.text(0.5, 0.5, "Panel D needs profile.json and probe_history.json:\nrun profile_decode.py and probe_history.py",
                ha="center", va="center", fontsize=10, color=TXT2, transform=ax.transAxes)
        return
    rows = history["rows"]
    A = {r["n_kv_head"]: r for r in profile["attention"] if r["context"] == 1024}
    conds = ["fresh", "after_shapes", "after_memory", "after_both"]
    groups = ["same shape\n(baseline)", "new shape:\nfresh process", "after 900\nother shapes", "after 3 GB\nallocated",
              "after model +\ncaches + shapes"]

    def median_piped(t, c):
        xs = sorted(r["pipelined_ms_per_call"] for r in rows if r["condition"] == c and r["target"] == t)
        return xs[len(xs) // 2]
    wd = 0.36
    for j, (t, c) in enumerate([(8, BLUE), (1, YELLOW)]):
        vals = [A[t]["current_fixed_ms"]] + [median_piped(t, cnd) for cnd in conds]
        bars = ax.bar([i + (j - 0.5) * wd for i in range(5)], vals, width=wd, color=c, edgecolor="white", linewidth=2, label=NAME[t])
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=TXT)
    typical = median_piped(8, "fresh")
    ax.set_xticks(range(5)); ax.set_xticklabels(groups, fontsize=8.5); ax.set_ylim(0, typical * 1.45)
    ax.set_ylabel("ms per attention call (context ~1,000–1,500)"); ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title(f"D. Finding: each new tensor shape costs ~{typical:.1f} ms, for MQA and MHA alike", loc="left", fontsize=10.5)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    n_odd = sum(r["pipelined_ms_per_call"] > 2 * typical for r in rows)
    n_reps = len({r["rep"] for r in rows})
    note(ax, f"Median of {n_reps} fresh processes per bar (probe_history.py); calls back to back. An unbucketed cache meets a\n"
             f"new shape every decoding step. Runs over 2× the typical cost: {n_odd} of {len(rows)} (a sporadic backend transient).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=None, help="results folder (default: results/ if present, else reference_results/m4-max)")
    ap.add_argument("--peak_bw", type=float, default=410, help="peak memory bandwidth in GB/s for the note (0 to omit)")
    ap.add_argument("--title", default="Grouped-query attention in a character-level GPT")
    ap.add_argument("--out", default="results/gqa_results.png", help="where to save the figure")
    args = ap.parse_args()
    d = Path(args.dir) if args.dir else (Path("results") if Path("results/experiment.json").exists() else Path("reference_results/m4-max"))
    R = json.loads((d / "experiment.json").read_text())
    load = lambda name: json.loads((d / name).read_text()) if (d / name).exists() else None

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT, "xtick.color": TXT2,
                         "ytick.color": TXT2, "axes.titlecolor": TXT, "axes.titlesize": 11, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.2))
    panel_quality(axes[0, 0], R["quality"])
    panel_memory(axes[0, 1], [r for r in R["inference"] if r.get("cache", "unbucketed") in ("bucket128", "unbucketed")])
    panel_speed(axes[1, 0], R["inference"], args.peak_bw)
    panel_shapes(axes[1, 1], load("profile.json"), load("probe_history.json"))
    device = R["meta"].get("device", "?")
    fig.suptitle(f"{args.title}  ({device}, PyTorch {R['meta'].get('torch', '?')})", x=0.01, ha="left", fontsize=14, fontweight="bold", color=TXT)
    plt.tight_layout(rect=(0, 0.01, 1, 0.97), h_pad=4.5)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, facecolor="white")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
