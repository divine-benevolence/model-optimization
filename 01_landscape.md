---
title: "The Optimization Landscape"
description: "What 'optimized' means — memory, latency, throughput, energy — how to tell which one binds, the five levers that move them, the ten-stage pipeline every technique sits in, and the 2026 default for each deployment target."
techniques: []
related:
  - { id: langmod-gpu, why: "The roofline and the GPU memory hierarchy in depth." }
  - { id: inference, why: "HPC inference notes: batching, serving economics, measurement." }
  - { id: chips, why: "Where the bytes and FLOPs physically come from." }
---

[← Back to Contents](./README.md)

# The Optimization Landscape

> **The one-sentence version:** Every optimization trades a little accuracy (or engineering time) for fewer bytes moved, fewer operations executed, or better use of the silicon — so the first job is to find out which of those your model is actually short of.

A trained network is a program whose cost is set by three numbers: how many **bytes** it has to move, how many **operations** it has to execute, and how well those bytes and operations fit the **hardware** they run on. The one hundred and twenty techniques in this atlas each attack one or more of those numbers. None of them is free, and many of them only pay off when a particular number is the one that binds. This chapter builds the mental model you need to pick, order and stack them; the rest of the atlas fills in the detail.

## Four budgets, one accuracy

"Make the model faster" hides at least four different requests. They respond to different techniques, and optimizing the wrong one is the most common way to spend a month and ship nothing.

| Budget | What bounds it | Typical symptom | Techniques that move it |
|---|---|---|---|
| **Memory footprint** | Bytes of weights + KV cache + activations | Model does not fit; batch capped by KV cache | Weight quantization, KV quantization, pruning, low-rank, GQA/MLA |
| **Latency** (one request) | Usually memory bandwidth (decode, small batch) or kernel launch overhead | Slow first token, slow tokens at batch 1 | Weight-only quantization, fusion, speculative decoding, early exit |
| **Throughput / cost** | Usually compute (large batch, prefill, vision) | GPUs at 100 % but tokens/s per dollar too low | W8A8/W4A4 with low-precision math, 2:4 sparsity, distillation to a smaller model |
| **Energy** | Data movement more than arithmetic | Battery, thermal throttling, datacenter power cap | Integer arithmetic, on-chip residency, dataflow mapping, smaller models |

Download size and fine-tuning memory are two more budgets that appear in practice; the atlas tags techniques with all six (`mem`, `lat`, `thr`, `energy`, `size`, `train`) so the [Technique Finder](finder.html) can filter by them.

<aside class="side"><span class="sk">energy</span>On a 45 nm process a 32-bit DRAM read costs roughly 640 pJ against 3.7 pJ for a 32-bit float multiply (Horowitz, ISSCC 2014) — two orders of magnitude. The ratio has moved with process nodes, but data movement still dominates.</aside>

Accuracy is the fifth axis, and it is a *budget* too: you decide up front how much of it you are willing to spend (half a point on a benchmark? no measurable change in KL divergence to the original?) and then buy as much speed as that budget allows. Chapter 22 is about measuring it honestly.

## Where the time goes: the roofline

A kernel is **memory-bound** when the processor waits for bytes and **compute-bound** when the bytes wait for the processor. The dividing line is the *ridge point*: peak FLOP/s divided by memory bandwidth. A kernel whose **arithmetic intensity** (FLOPs per byte moved) is below the ridge cannot use all the compute no matter how good the kernel is.

$$\text{time} \approx \max\!\left(\frac{\text{bytes moved}}{\text{bandwidth}},\ \frac{\text{FLOPs}}{\text{peak FLOP/s}}\right)$$

For a matrix multiply of an $m\times k$ activation by a $k\times n$ weight, FLOPs are $2mkn$ and the bytes are roughly the weight $kn$ plus the activations. When $m$ is small — decoding one token per sequence — the weight read dominates and intensity collapses to about $m$ FLOPs per weight byte. That single fact explains why weight-only quantization speeds up LLM decode and barely touches prefill.

```python
# Arithmetic intensity of LLM inference phases on an H100 SXM, and what bits buy at batch 1.
H100 = dict(bw=3.35e12, bf16=989e12, fp8=1979e12)   # bytes/s and dense FLOP/s

def gemm_intensity(m, k, n, bytes_per_el):
    flops = 2 * m * k * n
    moved = (m * k + k * n + m * n) * bytes_per_el
    return flops / moved

ridge = H100["bf16"] / H100["bw"]
print(f"ridge point (BF16): {ridge:.0f} FLOP/byte")
for name, m in [("decode, batch 1", 1), ("decode, batch 64", 64), ("prefill, 2048 tok", 2048)]:
    ai = gemm_intensity(m, 8192, 8192, 2)
    print(f"{name:18s} intensity {ai:7.1f} FLOP/B  -> {'compute' if ai > ridge else 'memory'}-bound")

P = 70e9
for bits in (16, 8, 4.25, 2.5):
    gb = P * bits / 8 / 1e9
    print(f"70B at {bits:>5} bits/weight: {gb:6.1f} GB of weights, <= {H100['bw'] / (gb * 1e9):5.1f} tok/s/seq at batch 1")
```

```text
ridge point (BF16): 295 FLOP/byte
decode, batch 1    intensity     1.0 FLOP/B  -> memory-bound
decode, batch 64   intensity    63.0 FLOP/B  -> memory-bound
prefill, 2048 tok  intensity  1365.3 FLOP/B  -> compute-bound
70B at    16 bits/weight:  140.0 GB of weights, <=  23.9 tok/s/seq at batch 1
70B at     8 bits/weight:   70.0 GB of weights, <=  47.9 tok/s/seq at batch 1
70B at  4.25 bits/weight:   37.2 GB of weights, <=  90.1 tok/s/seq at batch 1
70B at   2.5 bits/weight:   21.9 GB of weights, <= 153.1 tok/s/seq at batch 1
```

The bounds are ceilings, not predictions: real kernels reach 60–85 % of bandwidth, and the KV cache adds traffic that grows with context length. But the *shape* is right, and it tells you what each technique can and cannot do. Move the sliders below: at batch 1 every scheme is a horizontal line set by bytes per weight; past the knee the curves bend and only a faster math format helps.

<div class="lab" data-lab="roofline" id="lab-roofline"><noscript>Interactive lab: tokens per second against batch size for BF16, FP8, INT4 weight-only and NVFP4 on H100, B200 and RTX 4090, with the memory-bound and compute-bound regions.</noscript></div>

<div class="callout pitfall"><span class="ct">Pitfall</span>
<p>“We quantized to INT4 and it got no faster” almost always means one of three things: the workload was compute-bound (large-batch prefill) and the kernel still did BF16 math; the target has no 4-bit matrix unit (Hopper has FP8 but no FP4/INT4 tensor cores); or the time was never in the matmuls — it was in attention, sampling, launch overhead or the host.</p>
</div>

## The five levers

Every technique in the [Table](atlas.html) pulls one of five levers. Knowing which lever a technique pulls tells you what it can buy and what it will cost.

<div class="cards">
<div class="card c1"><span class="k">lever 1 · represent</span><h4>Fewer bits per number</h4><p>Number formats, calibration, PTQ, rotations, mixed precision, arbitrary widths. Shrinks bytes; with matching math units, also shrinks compute.</p><p><a href="02_number_formats.html">Ch 2–9</a></p></div>
<div class="card c3"><span class="k">lever 2 · skip</span><h4>Less work per input</h4><p>Pruning, N:M and block sparsity, activation sparsity, early exit, token merging, speculative decoding. Pays only when the hardware can skip what you removed.</p><p><a href="13_sparsity.html">Ch 13, 14, 17</a></p></div>
<div class="card c4"><span class="k">lever 3 · reshape</span><h4>Cheaper shapes</h4><p>Low-rank factorization, palettization, reparameterization, depthwise convolutions, efficient attention, NAS. Changes the computation itself.</p><p><a href="15_low_rank_and_sharing.html">Ch 15, 16</a></p></div>
<div class="card c2"><span class="k">lever 4 · recover</span><h4>Win the accuracy back</h4><p>QAT, distillation, QAD, LoRA. Not optimizations by themselves — they let the other levers go further.</p><p><a href="10_qat.html">Ch 10–12</a></p></div>
<div class="card c5"><span class="k">lever 5 · map</span><h4>Fit the silicon</h4><p>Fusion, layout, memory planning, partitioning, auto-tuning, NPU scheduling, dataflow folding. Same math, fewer wasted cycles.</p><p><a href="18_graph_optimization.html">Ch 18, 19</a></p></div>
</div>

Levers multiply when they hit *different* budgets — a model pruned to half its width, distilled, quantized to 4 bits and served with speculative decoding can be an order of magnitude cheaper than the original. They interfere when two techniques fight over the same tensor: two outlier transforms applied to the same activations, or a learned rounding that a later QAT run overwrites. Chapter 20 is entirely about that.

## The pipeline: ten stages

Techniques also have a natural *order*. You cannot fold a BatchNorm after you have quantized the convolution that precedes it; you should not quantize before you prune, because the pruning criterion would see quantization noise instead of weights. The atlas assigns every technique a **stage**:

<figure class="plate">
<div class="fig" data-fig="stages"><noscript>The ten stages: 0 design, 1 structural, 2 recovery, 3 graph prep, 4 transform, 5 sparsify, 6 quantize, 7 train-aware, 8 compile, 9 runtime.</noscript></div>
<figcaption>The ten pipeline stages, in application order. Each spec card in the atlas names its stage; the stack builder in Chapter 20 sorts any set of techniques into this order and checks the pairs.</figcaption>
</figure>

The order is not dogma — QAT (stage 7) is sometimes run *before* structured pruning on edge models, and speculative decoding (stage 9) can be designed in at stage 0 as multi-token-prediction heads — but departures should be deliberate.

## What 2026 defaults look like

The right first move depends on where the model runs. As of December 2026, this is what experienced teams reach for first — each row is a full recipe in [Chapter 20](20_stacking.html).

| Deployment | First move | Then | Usually avoid |
|---|---|---|---|
| LLM on Blackwell (B200/B300, RTX 50) | NVFP4 W4A4 PTQ with MSE block scales | QAD if the gap is > 1 %; FP8/NVFP4 KV; EAGLE-3 or DFlash drafter | INT4 rotations by default — NVFP4’s fine scale removes most of their benefit |
| LLM on Hopper / MI300 | FP8 W8A8 | FP8 KV; INT4 weights (W4A16/W4A8) only for memory | Expecting W4A4 speed — no 4-bit math units |
| LLM on one consumer GPU | AWQ/GPTQ INT4 g128 (W4A16) | KV INT8/FP8, draft-model speculation | Activation quantization for batch-1 latency |
| LLM on CPU / Apple silicon | GGUF Q4_K_M (imatrix below 4 bits) | Q8_0 KV, small draft model | Unfused dequant paths |
| MoE that does not fit | Expert pruning (REAP) | INT4/NVFP4 experts, FP8 attention | Expert merging before block-scaled quantization |
| CNN on a mobile NPU | BN fold → CLE → bias correction → AdaRound | QAT if > 1 % drop | Ops the NPU does not support (CPU fallback) |
| Detector on a GPU or automotive board | INT8 with Q/DQ, float head | DepGraph channel pruning + distillation | Quantizing the box decode |
| Diffusion transformer | Step distillation, or feature caching without training | SVDQuant W4A4 (low-rank branch), fused kernels | Plain W4A4 without outlier handling |
| FPGA / dataflow | QAT to 2–4 bits per layer | Folding to balance stages | Architectures with many branches |

<div class="callout trend"><span class="ct">2025–26 shift</span>
<p>Two years ago the debate was INT4 vs INT8 and whether to rotate. The arrival of block-scaled 4-bit floating point in silicon (NVFP4 and MXFP4) moved the frontier: with an FP8 scale for every 16 values, outliers are contained to their block, plain PTQ gets within a point or two on most LLMs, and quantization-aware <em>distillation</em> closes the rest. The open problems moved below 4 bits and into the KV cache.</p>
</div>

## How to read this atlas

Every technique gets the same four artefacts, so you can compare them at a glance:

- A **spec card** — what it is in one sentence, the datatype it was designed for, what it needs (no data, a calibration set, fine-tuning, a training run), how long it takes, what it buys, how risky it is for accuracy, where it pays off, what it stacks with and clashes with, the tools that implement it and the primary source. Ratings are 2-bit meters: four cells, quantized like everything else here.
- An **algorithm plate** — pseudocode you can step through line by line with ▶, each line annotated with what it does and why, and for many algorithms a figure that changes as you step.
- **Code that has been run** — NumPy or PyTorch on CPU, with the printed output pasted from the run. Toolkit snippets that need a GPU or a model download are marked as such.
- A place in a **stack** — links to the techniques it composes with, and the recipes in Chapter 20 that use it.

The same data is machine-readable: [`techniques.json`](assets/data/techniques.json) holds every record, with its designed-for datatype, and the recipes, and [`llms.txt`](llms.txt) tells an agent how to use them.

<div class="callout ponder"><span class="ct">Open question</span>
<p>If the next generation of accelerators makes 4-bit math as cheap as memory reads, decode stays memory-bound and prefill stops being compute-bound at the same time. Which of today’s techniques — most of which assume one regime or the other — still matter when both regimes are bandwidth-limited?</p>
</div>

## Key Takeaways

- Name the budget first — memory, latency, throughput or energy — because each responds to different techniques.
- Arithmetic intensity against the ridge point tells you whether bytes or FLOPs bind; LLM decode at small batch is memory-bound, so weight bytes set tokens per second.
- Bits only buy speed when the hardware has matching math units or when the workload is memory-bound.
- Five levers — represent, skip, reshape, recover, map — multiply when they hit different budgets and interfere when they act on the same tensors.
- Techniques have a natural order of application; the ten stages make that explicit and the stack builder enforces it.

## Check Yourself

<details class="check"><summary>A 13 B model decodes at batch 1 on a GPU with 1 TB/s of bandwidth. What is the upper bound on tokens per second in BF16, and in INT4 with group-128 scales?</summary>
<p>BF16: 26 GB of weights per token, so at most 1e12 / 26e9 ≈ 38 tokens/s. INT4 g128 at ≈ 4.16 bits per weight: 6.8 GB, so at most ≈ 148 tokens/s — about 3.85× faster, before KV-cache traffic and kernel efficiency.</p></details>
<details class="check"><summary>Why does weight-only quantization barely speed up prefill of a 4 k-token prompt?</summary>
<p>Prefill multiplies a 4096-row activation matrix by each weight: arithmetic intensity is in the thousands of FLOPs per byte, far above the ridge point, so the step is compute-bound. W4A16 kernels still compute in BF16, so the math time is unchanged; only a faster math format (FP8, FP4) helps.</p></details>
<details class="check"><summary>Your team quantized a model to W4A4 INT4 and runs it on H100s. Throughput did not improve. Why?</summary>
<p>Hopper has no INT4 (or FP4) tensor cores. The kernel must dequantize to FP8/BF16 before the matrix multiply, so the math rate is unchanged; at large batch you are compute-bound, so there is no gain — only the memory saving remains.</p></details>
<details class="check"><summary>Give an example of two techniques that interfere, and two that multiply.</summary>
<p>Interfere: SmoothQuant and a Hadamard rotation both reshape the same activation outliers; AdaRound’s learned rounding is overwritten by later QAT. Multiply: width pruning + distillation (fewer FLOPs) with FP8 quantization (cheaper FLOPs) and speculative decoding (fewer sequential steps).</p></details>
<details class="check"><summary>Why does the atlas place sparsification (stage 5) before quantization (stage 6)?</summary>
<p>Pruning criteria (magnitude, Hessian, activation-weighted) should see the real weights, and the quantizer’s rounding updates (GPTQ) must respect the mask. Quantizing first would make the criterion rank quantization noise and would waste the error compensation on weights that are then deleted.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Roofline: an insightful visual performance model | Williams, Waterman & Patterson, 2009 | [CACM](https://doi.org/10.1145/1498765.1498785) | The roofline model |
| Computing's energy problem (and what we can do about it) | Horowitz, ISSCC 2014 | [IEEE](https://doi.org/10.1109/ISSCC.2014.6757323) | Energy per operation vs per memory access |
| NVIDIA H100 Tensor Core GPU datasheet | NVIDIA, 2023 | [nvidia.com](https://www.nvidia.com/en-us/data-center/h100/) | 3.35 TB/s, 989 TFLOP/s BF16 dense |
| Quantization-Aware Distillation for NVFP4 Inference Accuracy Recovery | NVIDIA, Jan 2026 | [arXiv:2601.20088](https://arxiv.org/abs/2601.20088) | The 2026 NVFP4 + QAD default |
| Transforms for LLM Quantization: the Great Inversion and Format Co-Design | 2026 | [arXiv:2608.25188](https://arxiv.org/abs/2608.25188) | Rotations matter less under NVFP4 than INT4 |

---

**Next:** [Chapter 2 — Number Formats](02_number_formats.md) — every technique ends by storing numbers in some format, so we start with what each format can and cannot represent.

[← Back to Contents](./README.md)
