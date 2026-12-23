---
title: "Stacking Techniques"
description: "Putting techniques together: why order matters, twelve ordering rules, a compatibility matrix of what composes, clashes or is redundant, ordered recipes for 2026 deployment targets, an interactive stack builder that checks any combination, anti-patterns, and how gains compound."
techniques: []
related:
  - { id: langmod-qbench, why: "Benchmarks for the LLM quantization stacks." }
  - { id: inference, why: "Serving-side composition: batching, caching, speculation." }
  - { id: langmod-serve, why: "Where these stacks are deployed: vLLM, SGLang, TensorRT-LLM." }
---

[← Back to Contents](./README.md)

# Stacking Techniques

> **The one-sentence version:** Real deployments chain five to ten techniques, and the result depends as much on their order and their interactions as on the techniques themselves — prune before you quantize, recover before you compile, never apply two transforms to the same outlier, and train every downstream component against the compressed model you will actually ship.

The previous chapters each focused on one lever. This chapter is about using them together: the rules for ordering, the pairs that help or hurt each other, the recipes that work for common targets in 2026, and a builder that checks any stack you assemble.

## Why order matters

<figure class="plate">
<div class="fig" data-fig="stages"><noscript>The ten pipeline stages: 0 design, 1 structural, 2 recovery, 3 graph prep, 4 transform, 5 sparsify, 6 quantize, 7 train-aware, 8 compile, 9 runtime.</noscript></div>
<figcaption>Every technique in the atlas belongs to one of ten stages. Applying them in stage order avoids most interactions; the exceptions are deliberate and listed below.</figcaption>
</figure>

Order matters for three reasons. **Criteria must see the right tensor** — a pruning score computed on quantized weights ranks quantization noise; a calibration done before BN folding calibrates a tensor that will never exist. **Compensation must happen last** — GPTQ’s error feedback and AdaRound’s rounding are wasted if a later step changes the weights. **Recovery must target the final model** — a drafter, an adapter or a distillation run trained against the BF16 model learns to agree with a model you are not serving.

## Twelve ordering rules

1. **Design before compressing.** Architecture choices (GQA/MLA, depthwise blocks, reparameterizable blocks, ternary-from-scratch) are cheapest at stage 0; later stages cannot add them.
2. **Structural pruning before everything numeric.** Remove layers, heads, channels and experts in full precision, then recover.
3. **Recover structural changes with distillation before quantizing.** Quantization error and pruning error compound; fix the larger one first.
4. **Fold BatchNorm (and reparameterized branches) before calibration.** The deployed weight is the folded one.
5. **Equalize or transform before calibrating.** CLE, SmoothQuant, rotations and OCS change ranges; calibrate afterwards.
6. **One transform family per tensor.** Smoothing *or* rotation *or* learned affine transforms on a given activation — not two.
7. **Sparsify before quantizing.** Masks first, then quantize the survivors; SparseGPT can do both in one pass.
8. **Calibrate and round with error compensation last among PTQ steps.** GPTQ/AdaRound/AutoRound must see the final transformed, masked weights.
9. **Start QAT/QAD from the best PTQ.** Calibrated scales are the initialisation; learned rounding is discarded by QAT.
10. **Merge adapters in high precision, then quantize.** Never merge a LoRA into INT4/NF4/FP4 weights.
11. **Compile last, and recompile when shapes change.** Fusion, layout and tuning depend on the exact graph and shapes.
12. **Train runtime components against the shipped model.** Speculative drafters, early-exit thresholds and eviction budgets are tuned on the quantized, compiled target.

## The compatibility matrix

Each cell summarises how the row and column techniques interact when both are in a stack: **●** composes well, **→** composes if ordered correctly, **≈** redundant (two tools for the same job), **✕** clash, blank = independent. Hover a cell for the reason.

<div class="wide" id="compat" data-ids="bnfold,cle,smooth,quarot,spin,gptq,awq,adaround,mse,fp4wa,kvq,qat,qad,lora,qlora,nm,sparsegpt,wanda,llmstruct,expertprune,specdec,lptrain"><noscript>A matrix of 22 key techniques showing which pairs compose, require ordering, are redundant or clash. The same data is in techniques.json (stacks_with, clashes_with).</noscript></div>

## Ordered recipes {#fourteen-recipes}

These are the stacks the [Technique Finder](finder.html) proposes. Each step links to the section that explains it.

{% include recipe.html id="llm-blackwell" %}

{% include recipe.html id="llm-hopper" %}

{% include recipe.html id="llm-local" %}

{% include recipe.html id="llm-cpu" %}

{% include recipe.html id="llm-extreme" %}

{% include recipe.html id="llm-smaller" %}

{% include recipe.html id="moe-memory" %}

{% include recipe.html id="cnn-npu" %}

{% include recipe.html id="cnn-w4a8" %}

{% include recipe.html id="cnn-detector" %}

{% include recipe.html id="cnn-mcu" %}

{% include recipe.html id="vit-edge" %}

{% include recipe.html id="diffusion" %}

{% include recipe.html id="fpga-dataflow" %}

{% include recipe.html id="finetune-one-gpu" %}

{% include recipe.html id="no-data" %}

## Build and check your own stack

Pick techniques on the left — or press “Add to stack builder” on any spec card in the [Table](atlas.html), or send a recipe here from the [Finder](finder.html). The builder sorts them into application order and checks them against the clash list in every spec card plus the pairwise rules above (redundant transforms, order-sensitive pairs, missing recovery or missing quantizer). Your stack is saved in this browser.

<div class="builder wide" id="builder"><noscript>The stack builder needs JavaScript. The same rules are listed in the ordering rules and compatibility matrix above.</noscript></div>

## Anti-patterns

<div class="cards">
<div class="card c5"><span class="k">double transform</span><h4>SmoothQuant + rotation on the same tensor</h4><p>Both reshape the same activation outliers; the second undoes the assumptions of the first. Pick one family (rotation subsumes smoothing at 4 bits).</p></div>
<div class="card c5"><span class="k">lost rounding</span><h4>AdaRound before QAT</h4><p>QAT moves the weights; the learned up/down decisions are overwritten. Use PTQ results only to initialise QAT.</p></div>
<div class="card c5"><span class="k">merge into bits</span><h4>LoRA merged into 4-bit weights</h4><p>Re-quantizing W + BA rounds most of BA away. Merge into BF16, then quantize the merged model.</p></div>
<div class="card c5"><span class="k">wrong target</span><h4>Drafter trained on the BF16 model</h4><p>Acceptance falls when the served model is quantized. Train or fine-tune the drafter against the quantized target.</p></div>
<div class="card c5"><span class="k">no recovery</span><h4>Structured pruning, then straight to INT4</h4><p>Width/depth pruning without distillation loses most of its value, and quantization error stacks on top.</p></div>
<div class="card c5"><span class="k">format mismatch</span><h4>W4A4 on hardware without 4-bit math</h4><p>On Hopper, W4A4 dequantizes to FP8 — memory saved, no speed. Use FP8 W8A8 or W4A8 there.</p></div>
<div class="card c5"><span class="k">unfused</span><h4>Separate dequantize kernels</h4><p>A dequantize op that writes BF16 weights back to memory erases the benefit of low-bit weights. Check the profiler for fused kernels.</p></div>
<div class="card c5"><span class="k">perplexity only</span><h4>Validating a stack on perplexity</h4><p>Stacks fail first on long context, reasoning and retrieval. Measure KL to the original and task suites (Chapter 22).</p></div>
</div>

## How gains compound

When techniques act on different budgets they multiply. A back-of-envelope estimate for a 70 B dense model served on one B200 at batch 1, with the assumptions written into the code:

```python
P0 = 70e9                                   # parameters
bw = 8e12                                   # B200 HBM bandwidth, bytes/s
steps = [  # (name, parameter factor, bits per weight, effective tokens per target pass)
    ("BF16 baseline",                          1.00, 16.0, 1.0),
    ("width prune 70B->49B + distil",          0.70, 16.0, 1.0),
    ("+ NVFP4 weights (4.5 bpw)",              0.70,  4.5, 1.0),
    ("+ EAGLE-3 drafter (3 tokens/pass)",      0.70,  4.5, 3.0),
]
base = None
for name, pf, bits, tok in steps:
    gb = P0 * pf * bits / 8 / 1e9
    tps = tok * bw / (gb * 1e9)                       # memory-bound decode bound, KV traffic ignored
    base = base or tps
    print(f"{name:38s} weights {gb:6.1f} GB | <= {tps:6.0f} tok/s at batch 1 ({tps / base:4.1f}x)")
```

```text
BF16 baseline                          weights  140.0 GB | <=     57 tok/s at batch 1 ( 1.0x)
width prune 70B->49B + distil          weights   98.0 GB | <=     82 tok/s at batch 1 ( 1.4x)
+ NVFP4 weights (4.5 bpw)              weights   27.6 GB | <=    290 tok/s at batch 1 ( 5.1x)
+ EAGLE-3 drafter (3 tokens/pass)      weights   27.6 GB | <=    871 tok/s at batch 1 (15.2x)
```

Upper bounds, not predictions — kernels reach 60–85 % of bandwidth, the KV cache adds traffic, the drafter costs time, and the accuracy of each step must be verified. But the structure is the point: pruning, bits and speculation hit different factors of the same product, so they multiply; two methods that both cut bits (say NVFP4 and a rotation) do not.

<div class="callout ponder"><span class="ct">Open question</span>
<p>Stacks are designed greedily, one stage at a time, each step tuned with the previous ones fixed. Joint optimization — pruning masks, bit allocations and distillation trained together against one objective — is known to do better in small settings. What would it take to make joint compression the default at LLM scale?</p>
</div>

<div class="lab" data-lab="gain" id="lab-gain"><noscript>Interactive lab: Pruning, fewer bits and a drafter act on different costs. Change each and see the product.</noscript></div>

## Key Takeaways

- Order matters because criteria must see the right tensors, compensation must come last, and recovery must target the final model.
- Follow the stage order: design → structural → recovery → graph prep → transform → sparsify → quantize → train-aware → compile → runtime.
- One transform family per tensor; merge adapters in high precision; train drafters and thresholds against the shipped model.
- Gains on different budgets multiply; two techniques on the same budget do not.
- Use the recipes as starting points and the builder to check your own combinations.

## Check Yourself

<details class="check"><summary>Why should structural pruning be recovered with distillation before quantization rather than after?</summary>
<p>Pruning error is usually much larger than quantization error at 8 or 4 bits. Quantizing a damaged, unrecovered model stacks errors and calibrates on wrong activations; recovering first gives quantization a good starting point, and the quantizer’s calibration then sees the final activations.</p></details>
<details class="check"><summary>A team applies SpinQuant rotations and then SmoothQuant to the same layers. What goes wrong?</summary>
<p>Both target the same activation outliers. After rotation the activations are already flat; SmoothQuant’s per-channel scales then reintroduce channel-wise structure into the weights (and its α was not tuned for rotated data), with no benefit — at best redundant, at worst harmful. Use one.</p></details>
<details class="check"><summary>Why must a speculative drafter be trained against the quantized target?</summary>
<p>Acceptance depends on how closely the drafter’s distribution matches the served target’s. Quantization shifts the target’s distribution slightly; a drafter matched to BF16 is rejected more often, lowering tokens per pass.</p></details>
<details class="check"><summary>From the compounding example: why does going from 16 to 4.5 bits per weight give 3.6× while pruning to 70 % gives only 1.4×?</summary>
<p>At batch 1 decode time ∝ bytes read. 16/4.5 ≈ 3.6× fewer bytes; 1/0.7 ≈ 1.43× fewer parameters. They multiply (≈ 5×), and speculation’s 3 tokens per pass multiplies again.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Deep Compression | Han, Mao & Dally, ICLR 2016 | [arXiv:1510.00149](https://arxiv.org/abs/1510.00149) | Classic three-stage stack |
| Compact Language Models via Pruning and Knowledge Distillation | Muralidharan et al., 2024 | [arXiv:2407.14679](https://arxiv.org/abs/2407.14679) | Prune → distil → quantize |
| Quantization-Aware Distillation for NVFP4 Inference Accuracy Recovery | NVIDIA, 2026 | [arXiv:2601.20088](https://arxiv.org/abs/2601.20088) | NVFP4 → QAD |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | Edge PTQ pipeline order |
| SparseGPT | Frantar & Alistarh, 2023 | [arXiv:2301.00774](https://arxiv.org/abs/2301.00774) | Joint sparsify + quantize |
| EAGLE-3 | Li et al., 2025 | [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) | Speculation on top of compressed targets |

---

**Next:** [Chapter 21 — Toolkits & Workflows](21_toolkits.md) — the tools that implement these stacks in 2026, and a day-one workflow.

[← Back to Contents](./README.md)
