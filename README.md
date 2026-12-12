# Grouped-query attention in a character-level GPT, from scratch

A small GPT written from scratch in PyTorch and trained on Tiny Shakespeare. I used it to learn how language-model pretraining works from first principles, and to measure what **grouped-query attention (GQA)** buys and what it costs compared with standard **multi-head attention (MHA)** and **multi-query attention (MQA)**: validation loss, KV-cache memory and decoding speed. Every component has an accompanying notebook that derives it and checks each claim numerically. The decoding benchmark is profiled down to the cause of an unexpected slowdown on Apple's GPU backend.

> **About these results.** All numbers and figures in this README are from **my own runs on an Apple M4 Max** (14-core CPU, 32-core GPU, 36 GB, PyTorch 2.15 with the MPS backend), stored in [`reference_results/m4-max/`](reference_results/m4-max/). Quality numbers (validation loss) should come out close on other machines. Speed, memory-bandwidth and profiling numbers depend on the hardware and PyTorch version, so yours will differ, and the MPS-specific findings may not apply to CUDA or CPU at all.

> **How this was built.** This is a learning project, built step by step with **Claude** (Anthropic's AI assistant) as tutor and pair programmer. Claude wrote most of the code, the notebook derivations and this README. I set the goals and the order of the steps, worked through the notebooks and their questions, ran every experiment on my own machine, and pushed the investigation of the decoding anomaly to a conclusion. See [How this project was built](#how-this-project-was-built).

![Results on an Apple M4 Max](reference_results/m4-max/gqa_results.png)

## Results at a glance (my runs, Apple M4 Max)

Quality: 3 seeds per configuration; the model is 4 layers, $C=128$, 8 query heads. Decoding: a larger untrained benchmark model with a bucketed KV cache. The [profiling section](#finding-a-new-tensor-shape-at-every-step-is-expensive-on-mps) explains why the cache is bucketed.

| | **MHA** | **GQA-4** | **GQA-2** | **MQA** |
|---|---|---|---|---|
| Key/value heads $G$ | 8 | 4 | 2 | 1 |
| Parameters | 796k | 730k | 698k | 681k |
| Validation loss, nats/char (mean ± sd) | **1.5623** ± 0.0060 | 1.5746 ± 0.0096 | 1.5802 ± 0.0064 | 1.5850 ± 0.0022 |
| Δ vs MHA, paired by seed [95% CI] | | +0.012 [−0.025, +0.050] | +0.018 [−0.006, +0.041] | **+0.023 [+0.010, +0.036]** |
| KV cache at 2,048 tokens (batch 16, float32) | 1,024 MiB | 512 MiB | 256 MiB | 128 MiB |
| Decoding time per step at 2,048 tokens | 4.63 ms | 4.19 ms | 2.78 ms | **1.98 ms** |
| Decoding speedup vs MHA at 2,048 tokens | 1.00× | 1.10× | 1.67× | **2.34×** |
| Training throughput | 376k tok/s | 294k tok/s | 336k tok/s | 366k tok/s |

**Findings**
1. **Quality falls steadily as key/value heads are removed.** All 9 paired differences (3 seeds × 3 configurations) are positive. MQA's cost is significant on its own ($+0.023$ nats, $t=7.4$, 2 df). GQA-4 and GQA-2 aren't individually significant with 3 seeds, but a pooled fit across all 12 runs (with a separate intercept per seed) gives **+0.0074 nats per halving of the KV heads** (SE 0.0016, $t=4.6$, 8 df, $p\approx0.002$). The ordering (MHA < GQA < MQA) agrees with the GQA paper. The effects are small: MQA costs 0.033 bits per character, about 1.5% of the loss.
2. **KV-cache memory shrinks exactly by $H/G$.** Memory measured on the GPU is within 1.2–1.4% of the formula $2\cdot L\cdot G\cdot d_h\cdot T\cdot B\cdot b$.
3. **Decoding is limited by memory bandwidth, and GQA speeds it up accordingly.** MQA decodes 2.34× faster than MHA at 2,048 tokens and GQA-2 1.67× faster; at 128 tokens the speedups are only 1.03–1.19×. All 16 (configuration, context) points fit $t = 1.20\text{ ms} + \text{bytes read}/310\text{ GB/s}$ ($R^2=0.88$), 76% of the M4 Max's 410 GB/s peak. GQA-4 gains less than its bytes predict (1.10×), because its attention kernel runs at a lower effective bandwidth (see below).
4. **Profiling finding.** A first version of the benchmark showed MQA decoding 1.7–2.7× *slower* than MHA. Profiling separated two effects:
   - **A steady per-shape cost in PyTorch's MPS backend.** A KV cache that grows by one token per step presents a new tensor shape at every step, and the first call with a new shape costs our attention about **1.5 ms, for every configuration alike**, against 0.05–0.2 ms for a shape it has already seen. A bucketed cache, whose shapes change every 128 tokens, removes it and recovers the expected ordering.
   - **A sporadic transient that wasn't MQA's.** MQA's extra 4.5–8 ms didn't depend on its shape, the operation, the cache length, memory pressure or what the process had run before. In 24 controlled fresh-process runs, MQA's per-shape cost equalled MHA's in 23. It had coincided with MQA's place in the earlier benchmark orders.
5. **GQA doesn't speed up training at this scale, as predicted.** It was in fact 3–22% slower, consistently across seeds. That's most likely the cost of copying the key/value heads for the training path, which outweighs the small FLOP saving.

## Quick start

```bash
git clone <this repository's URL> gpt-gqa && cd gpt-gqa
python -m venv .venv && source .venv/bin/activate      # or: conda create -n gpt-gqa python=3.11
pip install -r requirements.txt

python experiment.py --quick      # one-minute smoke test of the whole pipeline, any machine
jupyter lab                       # then open data.ipynb and work through the notebooks in order
```

The code picks the fastest available device automatically: an NVIDIA GPU (`cuda`), an Apple-silicon GPU (`mps`) or the CPU. Everything runs on a CPU; it's just slower.

| What | Time on an M4 Max | Time on a laptop CPU (rough) |
|---|---|---|
| `python train.py` (one model, 2,000 steps) | ~30 s | ~5 min |
| `python experiment.py` (12 training runs + decoding benchmark) | ~8 min | an hour or more |
| `python profile_decode.py`, `probe_shapes.py`, `probe_history.py` | 1–3 min each | longer, and the per-shape effect is MPS-specific |

## Learning path

Each step is a Python module (the code later steps import) plus a notebook with the same name. The notebook derives the ideas mathematically, tests every claim numerically, has 🧪 cells to experiment with, and ends with check-your-understanding questions with collapsible hints and answers. Work through them in order:

| Step | Code | Notebook covers |
|---|---|---|
| 1. Data and tokeniser | `data.py` | Character vocabulary; why the validation split must be contiguous; uniform, unigram and smoothed baselines; why unseen characters give infinite loss |
| 2. One attention head | `attention_head.py` | Attention as a data-dependent, row-stochastic, lower-triangular matrix; a **proof of causality** checked with the full Jacobian; why the mask must go *before* the softmax; the $1/\sqrt d$ factor from the variance and the softmax Jacobian ($\operatorname{tr}J = 1-\lVert\alpha\rVert^2$); the online softmax behind FlashAttention |
| 3. The GPT | `model.py` | Batched multi-head attention matching $H$ separate heads exactly; **GQA as MHA with key/value weights tied within groups** (proved and checked); MLP; residual connections (gradient falls to ~$10^{-15}$ at 64 layers without them); LayerNorm and the $1/\sqrt{2L}$ scaled initialisation; why position embeddings are needed (one-block proof, and how the causal mask leaks order from the second block); a derivation of the initial loss |
| 4. Training | `train.py` | Cross-entropy as KL divergence plus the data's entropy, and $\nabla_z\ell=p-e_y$; minibatch noise $\propto1/\sqrt B$ (measured); AdamW written by hand to match PyTorch exactly; why warmup and cosine decay (noisy-quadratic derivation, theory 0.0263 vs simulation 0.0258); evaluation with standard errors and shared evaluation batches; temperature and top-k sampling; trained attention maps |
| 5. Experiment | `experiment.py`, `profile_decode.py`, `probe_shapes.py`, `probe_history.py` | Arithmetic intensity of decoding, $\tfrac2b\cdot\tfrac HG$ FLOP/byte; a time model limited by memory bandwidth; a **KV cache with copy-free grouped attention** and optional bucketing; experimental design with seed pairing and $t$-tests; the per-shape overhead finding |

## Repository layout

```
data.py, attention_head.py, model.py, train.py    the model and training code (steps 1–4)
experiment.py                                     step 5: quality runs + decoding benchmark -> results/
profile_decode.py, probe_shapes.py,               decoding-overhead investigation on MPS -> results/
  probe_history.py
make_figure.py                                    draws the 4-panel figure from a results folder
*.ipynb                                           one notebook per step (outputs cleared: run them yourself)
data/input.txt                                    Tiny Shakespeare (1.1M characters)
reference_results/m4-max/                         my results: experiment.json (incl. the first, unbucketed
                                                  benchmark under "inference_v1"), quality/ (12 run logs),
                                                  profile.json, probe.json, probe_history.json,
                                                  summary.json, gqa_results.png
requirements.txt
```

Your own runs write to `results/` (ignored by git), and `experiment.ipynb` and `make_figure.py` use them automatically when present, falling back to the reference results otherwise.

## Method

**Model.** Decoder-only transformer with pre-LayerNorm: learned position embeddings, tied input and output embeddings, GELU MLP ($4C$ hidden width), no biases. $L=4$, $C=128$, $H=8$ query heads ($d_h=16$), context 128. `n_kv_head` $=G$ is the only thing that changes between configurations. Query head $h$ uses key/value group $\lfloor h/(H/G)\rfloor$.

**Training.** AdamW ($\beta=(0.9, 0.99)$, weight decay 0.1 on matrices only), peak learning rate $3\times10^{-3}$ with 100 warmup steps and cosine decay to $3\times10^{-4}$, gradient clipping at 1.0, batch $32\times128$ characters, 2,000 steps (8.2M characters, about 8 passes over the training split). About 21–31 s per run on the M4 Max's GPU.

**Fair comparison.**
- Runs with the same seed see **identical training batches** (a dedicated data generator per seed) and **identical evaluation batches**.
- The final metric is the exact loss over all 111,540 validation characters, so it has no sampling noise.
- Differences are computed **paired by seed**, which cancels the variance that comes from data order.
- What isn't matched: parameter count (GQA shrinks $W_K, W_V$) and the initial weights (the shapes differ). This is the standard comparison (same shape, fewer key/value heads), so part of the quality cost may come from having fewer parameters.

**Inference benchmark.** Speed and memory depend on the architecture, not the trained weights, so they're measured on a larger, *untrained* model: $L=8$, $C=512$, $H=8$, $d_h=64$, batch 16, float32, 101 MiB of weights. For each context length, a prompt is prefilled into a preallocated KV cache, then, after 3 warm-up steps, decoding is timed as the median of 3 runs of 32 single-token steps. Two cache variants are measured in the same run: *unbucketed*, where attention reads exactly the positions filled so far, and *bucketed*, where it reads the buffer rounded up to a multiple of 128 and masks the padding.

The cache stores only the $G$ distinct heads. Grouped attention stacks each group's $r=H/G$ query heads along the sequence axis, so one batched matmul reads each group's keys and values **once**. The usual alternatives (`repeat_interleave`, or broadcasting a `(B,G,r,T,d)` query) both materialise $r$ copies of K and V, which would cancel the saving being measured. Cached decoding, with or without buckets, matches an uncached forward pass to within $6\times10^{-7}$ and gives identical greedy text for every $G$.

## Results

### Quality
| Seed | MHA | GQA-4 | GQA-2 | MQA |
|---|---|---|---|---|
| 0 | 1.5649 | 1.5664 (+0.0015) | 1.5729 (+0.0080) | 1.5834 (+0.0185) |
| 1 | 1.5666 | 1.5722 (+0.0056) | 1.5851 (+0.0185) | 1.5876 (+0.0210) |
| 2 | 1.5555 | 1.5851 (+0.0296) | 1.5825 (+0.0270) | 1.5842 (+0.0287) |

The spread between seeds for MHA alone (sd 0.006) is about as large as the GQA-4 effect, which is why 3 seeds can't resolve GQA-4 on its own. Pooling across configurations, under the assumption that loss rises roughly linearly in $\log_2(H/G)$, gives the trend estimate quoted above. For reference: uniform guessing scores 4.17, a unigram model 3.35 and a bigram model 2.48, so every configuration here is far below the baselines and the differences between them are second-order.

### Memory
At 2,048 tokens and batch 16, the cache takes 1,024 MiB for MHA, 512 for GQA-4, 256 for GQA-2 and 128 for MQA (formula). The memory measured on the GPU for each preallocated cache is within 1.2–1.4% of the formula, for example 1,216 MiB measured against 1,202 MiB computed for MHA's buffer. MHA's cache at 2,048 tokens is **10× the size of the model's weights**: at realistic serving batch sizes, the cache, not the model, sets the memory budget.

### Decoding speed
Milliseconds per decoding step (batch 16, bucketed cache), with the ideal time if the step only had to read its bytes at 410 GB/s:

| Context | MHA | GQA-4 | GQA-2 | MQA |
|---|---|---|---|---|
| 128 | 1.61 | 1.57 | 1.37 | 1.35 |
| 512 | 2.25 | 2.13 | 1.66 | 1.39 |
| 1,024 | 3.10 | 2.86 | 2.08 | 1.61 |
| 2,048 | 4.63 | 4.19 | 2.78 | 1.98 |
| *ideal at 2,048* | *2.94* | *1.58* | *0.90* | *0.56* |

This is the pattern the bandwidth model predicts. At short contexts the weights (101 MiB) dominate the bytes read and every configuration costs about the same. As the context grows, the cache dominates and the time separates by $G$. A least-squares fit over all 16 points gives a fixed cost of 1.20 ms per step (launching about a hundred small GPU kernels from Python) plus bytes read at an effective **310 GB/s**, 76% of peak ($R^2=0.88$).

**Why GQA-4 gains only 1.10×.** Timing a single attention layer at 1,024 tokens with a fixed shape shows that the attention kernels don't all reach the same bandwidth. MHA's reads 67 MB in 0.195 ms (344 GB/s), while GQA-4's reads half as much in 0.174 ms (193 GB/s); GQA-2 and MQA reach 177 and 134 GB/s. Smaller transfers pay a larger share of fixed per-kernel latency, and the matmul shapes differ ($r$ query rows per group). So halving the bytes doesn't halve the time.

### Finding: a new tensor shape at every step is expensive on MPS
The first version of this benchmark used an unbucketed cache and gave results the bandwidth model couldn't explain: MHA was flat at about 3 ms per step up to 1,024 tokens, and **MQA took about 8 ms per step at every context length**, 1.7–2.7× slower than MHA despite reading the fewest bytes. (The same code made MQA the fastest configuration on a CPU.) Data: `reference_results/m4-max/profile.json`. `profile_decode.py` isolates the cause by timing one attention layer at 1,024 tokens in three ways (milliseconds per call; MQA's 4.61 turns out not to be reproducible, see below):

| | MHA | GQA-4 | GQA-2 | MQA |
|---|---|---|---|---|
| Our attention, same shape every call | 0.195 | 0.174 | 0.095 | 0.063 |
| Our attention, **new shape every call** | **1.50** | **1.57** | **1.50** | **4.61** |
| PyTorch fused SDPA (`enable_gqa=True`), new shape every call | 0.27 | 0.14 | 0.08 | 0.08 |

The arithmetic is cheap. What's expensive is the **first call with a tensor shape the backend hasn't seen before**, consistent with per-shape kernel preparation in the MPS backend's matmul path. The fused kernel has no such penalty. With an unbucketed cache, the attention length grows by one every step, so **every decoding step pays this cost once** (all 8 layers share the shape, so they share one preparation). That accounts for MHA's original flat ~3 ms. MQA's larger figure needed more work to explain; see [What triggered MQA's larger penalty](#what-triggered-mqas-larger-penalty).

Measured in the same run, the bucketed cache removes the overhead (milliseconds per step, unbucketed → bucketed):

| Context | MHA | GQA-4 | GQA-2 | MQA |
|---|---|---|---|---|
| 128 | 2.76 → 1.61 | 2.77 → 1.57 | 2.88 → 1.37 | 2.94 → 1.35 |
| 512 | 2.70 → 2.25 | 2.74 → 2.13 | 2.84 → 1.66 | 7.91 → 1.39 |
| 1,024 | 2.90 → 3.10 | 3.07 → 2.86 | 2.87 → 2.08 | 2.92 → 1.61 |
| 2,048 | 4.50 → 4.63 | 4.05 → 4.19 | 2.96 → 2.78 | 7.96 → 1.98 |

Two details:
- **Bucketing has a cost too.** Each step reads up to 127 positions of padding: 4–13% extra cache reads between 512 and 2,048 tokens. For MHA at 1,024–2,048 tokens that costs more than the per-shape overhead saves, so MHA is slightly slower bucketed.
- **MQA's large penalty was intermittent in the full model.** Unbucketed, it hit at 512 and 2,048 tokens but not at 128 or 1,024 (where MQA took 2.9 ms, like the others). Bucketing removed it in every case. The next section investigates it.

#### What triggered MQA's larger penalty
Two further probes, each part in fresh Python processes so that no measurement inherits kernels prepared by another:

**`probe_shapes.py` ruled out the shape.**
- **The cache length doesn't matter.** Timing every cache length from 64 to 2,304, the first call at a new length costs a median of 1.7–2.3 ms for **MQA and MHA alike**, with no dependence on the length's value (no pattern by parity or by multiples of 8, 16 or 32). The second call at the same length costs 0.3–0.7 ms.
- **No single operation or dimension is responsible.** The cost is split between the two matmuls (about 1 ms each; softmax 0.2 ms), and it's the same for 1–16 query rows per group, for batch counts of 16–128, and whether the keys are a slice of the cache buffer or a fresh tensor.
- **The penalty didn't appear at all.** Timed step by step in a fresh process, MQA decoded faster than MHA at every context.

**`probe_history.py` ruled out process history.** It measured the per-shape cost, back to back as in the benchmark, for MQA and MHA in fresh processes under four starting conditions, with 3 repeats each:

| Condition (median of 3 processes) | MQA | MHA |
|---|---|---|
| fresh process | 1.54 ms | 1.53 ms |
| after 900 new shapes for the other configurations | 1.46 ms | 1.52 ms |
| after allocating and holding 3 GB on the GPU | 1.47 ms | 1.47 ms |
| after a benchmark-sized model, KV caches and many shapes | 1.47 ms | 1.47 ms |

In **23 of 24** runs, MQA matched MHA within noise. The exception was the very first process of the run: MQA's back-to-back calls averaged 8.5 ms, although the call-by-call measurement made just before it, in the same process, was normal (2.1 ms).

**Conclusion.** The large penalty isn't a property of MQA, its tensor shapes, any particular operation, memory pressure or the earlier history of the process. It's a **sporadic transient in the GPU backend** that can't be reproduced on demand, and in the earlier benchmarks it happened to coincide with MQA's slot in the run order. Timing measurements can't attribute it further. Doing that would mean recording a Metal System Trace (Instruments) across many repeated runs until it recurs. For the GQA comparison, the conclusion that matters is settled: **MQA's per-shape cost is the same as MHA's, and with bucketed shapes MQA is the fastest configuration at every context length.**

The general lesson is the reason production inference engines use **static or bucketed shapes** (and graph capture) for decoding: on backends that specialise kernels by shape, a shape that changes every step can cost more than the arithmetic it describes, and it can hide the very effect being measured.

### Training throughput
GQA saves at most $(1-G/H)/6\approx15\%$ of a block's matmul FLOPs (only $W_K$ and $W_V$ shrink; $QK^\top$ and $AV$ don't change), and training is limited by compute, not memory. As predicted, there's no speedup. The measured slowdowns (GQA-4 0.78×, GQA-2 0.89×, MQA 0.97×, consistent across all three seeds) are most likely the cost of `repeat_interleave`, which copies the key/value heads for the fused attention kernel. At this tiny scale that's comparable to the FLOPs it replaces. The profiling above suggests the fix: PyTorch's `scaled_dot_product_attention(..., enable_gqa=True)` shares heads without copying them.

## Limitations and next steps
- **Scale.** A 0.8M-parameter model with 8 heads and a 128-token context is a long way from production models. Capacity effects may differ at scale, in either direction.
- **Seeds.** Three seeds resolve MQA's cost but not GQA-4's. More seeds would narrow the confidence intervals: the SE shrinks as $1/\sqrt n$, and the critical $t$ falls quickly as degrees of freedom grow.
- **Parameter matching.** Widen the GQA models to match MHA's parameter count, to separate "fewer KV heads" from "fewer parameters".
- **Uptraining.** Convert a trained MHA checkpoint to GQA by mean-pooling the key and value heads within each group, then continue training briefly. This is how the GQA paper builds GQA models, and the step-4 checkpoint makes it a cheap experiment here.
- **Decoding on MPS.**
  - Catch the sporadic backend transient in a Metal System Trace (Instruments) across many repeated runs. Timing probes ruled out shape, operation, memory and process history as triggers.
  - Combine the fused `enable_gqa` kernel with bucketed shapes (an attention mask for the padding).
  - Repeat in float16.
- **Training speed.** Replace `repeat_interleave` with `enable_gqa=True` in the training path and re-measure throughput.

## Reproducing my results

```bash
python experiment.py              # on a Mac: caffeinate -i python experiment.py (stops it sleeping)
python profile_decode.py          # where does a decoding step's time go? (about 1 min)
python probe_shapes.py            # what drives the per-shape cost? (about 2 min)
python probe_history.py           # does process history matter? (about 3 min)
python make_figure.py             # -> results/gqa_results.png
```

Finished training runs are cached in `results/quality/`, so the experiment resumes if interrupted, and `python experiment.py --part inference` re-runs only the speed and memory benchmark. To compare with mine, open `experiment.ipynb` after running the experiment (it reads `results/`), or run `python make_figure.py --dir reference_results/m4-max` to redraw my figure. Training is seeded, so validation losses should land close to mine on similar software; timings won't match on different hardware.

## How this project was built

I built this over about a week to learn the fundamentals of language-model pretraining properly, and to have a workbench I can come back to and experiment with. I worked through it with **Claude**, Anthropic's AI assistant, used as a tutor and pair programmer:

- **Claude wrote** most of the Python code, the notebooks (including the derivations, experiments and check-your-understanding questions), the figure and this README, and ran checks in its own sandbox before handing anything over.
- **I** chose the project and its six steps, set the level of mathematical detail, worked through the notebooks and their check-your-understanding questions (my questions about how batch and block size affect the loss, and about characters missing from the training data, became 🧪 sections in `data.ipynb`), ran all the experiments on my machine, and decided to investigate the decoding anomaly until it was explained.
- **Mistakes were caught by the project's own checks.** An early proof that a GPT without position embeddings can't see word order turned out to hold for one block only, which the notebook's experiment showed, so the notebook now explains why. A residual-connection experiment was redesigned when it failed to show the effect. The first explanation of MQA's slow decoding ("its tensor shape triggers a bigger penalty") was refuted by `probe_history.py`, and the README reports what the evidence supports instead.

So this is my learning project, not solo work. The results are from my own runs, and the understanding is what I was after.

## Acknowledgements
- The Tiny Shakespeare dataset and the overall training setup follow Andrej Karpathy's *char-rnn* and *nanoGPT*.
- Built with the help of Claude (Anthropic).

## References
- Vaswani et al. (2017). *Attention Is All You Need.*
- Shazeer (2019). *Fast Transformer Decoding: One Write-Head is All You Need.* arXiv:1911.02150 (multi-query attention).
- Ainslie et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* arXiv:2305.13245.
- Dao et al. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.*
- Loshchilov & Hutter (2019). *Decoupled Weight Decay Regularization* (AdamW).
- Karpathy, *char-rnn* (the Tiny Shakespeare dataset) and *nanoGPT*, which inspired the training setup.
