---
title: "Evaluating & Debugging"
description: "Knowing whether an optimized model is still the model you meant to ship: KL divergence and flip rates instead of perplexity alone, task suites that break first, statistically honest comparisons (paired bootstrap), performance measurement (TTFT, TPOT, throughput at an SLA), and a debugging playbook — layer-wise SQNR sweeps, outlier histograms, bisection and a symptom-to-fix table."
techniques: []
related:
  - { id: langmod-eval, why: "Evaluating language models without fooling yourself." }
  - { id: evals, why: "The companion guide to evaluation." }
  - { id: metrics, why: "Definitions of the metrics used here." }
  - { id: weight-analysis, why: "Per-channel weight distributions and histograms for diagnosing quantization issues." }
---

[← Back to Contents](./README.md)

# Evaluating & Debugging

> **The one-sentence version:** Compare the optimized model with the original token by token — KL divergence and how often the top answer flips — on the tasks that break first (long context, reasoning, retrieval, code), with confidence intervals, and when something breaks, find the layer by measuring each one’s error rather than by guessing.

An optimization is only finished when you can show it did not change the model in ways that matter. That is harder than it sounds: average perplexity barely moves while specific capabilities collapse, small benchmark differences are often noise, and speed measured the wrong way can be off by integer factors. This chapter is the measurement and debugging companion to everything before it.

## Compare distributions, not just scores

The most sensitive single signal is how far the optimized model’s next-token distribution has moved from the original’s, on the same inputs:

- **KL divergence** $\operatorname{KL}(p_{\text{orig}}\,\Vert\,p_{\text{opt}})$ per token, averaged — and its upper percentiles, because damage concentrates in a few tokens.
- **Top-1 agreement / flip rate** — how often the argmax token differs. For multiple-choice benchmarks, count *flips* (answers that change, right→wrong and wrong→right) rather than only the net accuracy change.
- **Perplexity** — cheap and familiar, but an average of log-likelihoods: errors on rare, high-stakes tokens drown in thousands of easy ones.

```python
import numpy as np
rng = np.random.default_rng(0)
T, V = 50_000, 32
logits = rng.standard_normal((T, V)) * 3
targets = np.array([rng.choice(V, p=np.exp(l - l.max()) / np.exp(l - l.max()).sum()) for l in logits])
logp = lambda z: z - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)) - z.max(1, keepdims=True)

# "quantized" model: small noise everywhere, plus a systematic error on 2 % of positions (e.g. one broken capability)
q = logits + 0.05 * rng.standard_normal((T, V))
hit = rng.random(T) < 0.02
q[hit] += rng.standard_normal((hit.sum(), V)) * 3

lp, lq = logp(logits), logp(q)
ppl = lambda l: np.exp(-l[np.arange(T), targets].mean())
kl = (np.exp(lp) * (lp - lq)).sum(1)
flips = (lp.argmax(1) != lq.argmax(1))
print(f"perplexity: original {ppl(lp):.3f} -> optimized {ppl(lq):.3f}  ({100 * (ppl(lq) / ppl(lp) - 1):+.1f} %)")
print(f"mean KL {kl.mean():.4f} | 99th-percentile KL {np.quantile(kl, 0.99):.3f} | top-1 flips {flips.mean():.1%}")
print(f"flips on the 2 % damaged positions: {flips[hit].mean():.1%} vs elsewhere {flips[~hit].mean():.1%}")
```

```text
perplexity: original 4.310 -> optimized 4.500  (+4.4 %)
mean KL 0.0437 | 99th-percentile KL 1.907 | top-1 flips 3.2%
flips on the 2 % damaged positions: 69.9% vs elsewhere 2.0%
```

A few-percent perplexity change hides a slice of positions where the model now disagrees with itself more than half the time — exactly the pattern of a capability that quantization broke. The KL tail and the flip rate expose it.

## What breaks first

Optimized models rarely fail uniformly. In published evaluations and practice, the first casualties are:

| Capability | Why it is fragile | How to test |
|---|---|---|
| Long-context retrieval | KV quantization/eviction, small attention errors accumulate over thousands of positions | needle-in-a-haystack variants, RULER-style suites, long-document QA |
| Multi-step reasoning, math | errors compound over long generations; reasoning traces are long | GSM8K-class and competition math, chain-of-thought tasks with exact-match scoring |
| Code | exactness matters; one wrong token fails a test | execution-based benchmarks (pass@k) |
| Knowledge recall / rare facts | rare tokens and rare features live in small weights and outlier channels | closed-book QA, rare-entity probes |
| Instruction following & safety behaviour | post-training behaviour sits in small weight changes | instruction-following suites, refusal/safety evals |
| Multilingual | less-represented languages use less-calibrated features | per-language task subsets |

Calibrate on, and evaluate on, the distribution you will serve. And evaluate the *whole stack* — quantized model, compiled engine, sampling settings, drafter — not each piece alone.

## Is the difference real?

A 0.8-point drop on a 1 000-question benchmark sounds like a regression. It may be noise. Because the original and optimized models answer the *same* questions, use a **paired** test: bootstrap over questions, resampling the per-question difference.

```python
import numpy as np
rng = np.random.default_rng(1)
n = 1000
base = rng.random(n) < 0.72                                      # original model correct on ~72 %
flip_down = base & (rng.random(n) < 0.04)                         # 4 % of its correct answers break
flip_up = ~base & (rng.random(n) < 0.08)                          # ... and some wrong answers get fixed
opt = (base & ~flip_down) | flip_up
diff = opt.astype(int) - base.astype(int)
boot = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(10_000)])
lo, hi = np.quantile(boot, [0.025, 0.975])
print(f"accuracy: original {base.mean():.3f}, optimized {opt.mean():.3f}, difference {diff.mean() * 100:+.1f} points")
print(f"95 % paired-bootstrap CI for the difference: [{lo * 100:+.1f}, {hi * 100:+.1f}] points")
print(f"answers that changed: {np.mean(diff != 0):.1%} ({np.sum(diff == -1)} right->wrong, {np.sum(diff == 1)} wrong->right)")
```

```text
accuracy: original 0.706, optimized 0.707, difference +0.1 points
95 % paired-bootstrap CI for the difference: [-1.3, +1.5] points
answers that changed: 4.9% (24 right->wrong, 25 wrong->right)
```

The net change is a fraction of a point and its interval comfortably spans zero — yet about one answer in twenty changed, in both directions. Both facts matter: the aggregate difference is within noise, and the model is measurably *different*. For release decisions, report the interval, the flip counts and the KL; for regression testing, fix the evaluation set, seeds and sampling parameters and compare against a stored baseline.

<div class="lab" data-lab="paired" id="lab-paired"><noscript>Interactive lab: Two models on the same questions: the interval of the difference, and how many questions you would need.</noscript></div>

## Measuring performance honestly

- **Separate the phases.** For LLMs report **time to first token** (prefill-bound), **time per output token** (decode-bound) and **throughput at a latency SLA** (tokens/s/GPU while p95 TPOT stays under a target) — a single “tokens per second” mixes them.
- **Use the real shapes.** Batch size, prompt and output lengths, and concurrency change which kernels run and which regime binds (Chapter 1).
- **Warm up and synchronise.** Exclude compilation, autotuning and first-call allocation; on GPUs, time with device events and synchronise before reading the clock.
- **Measure memory, not just parameters.** Peak memory includes the KV cache, activations, workspace and fragmentation.
- **Measure energy where it matters.** Power counters (NVML, RAPL, device telemetry) under the real workload; energy per token or per inference is often the real edge budget.

```python
# no-run — GPU timing done right (PyTorch)
import torch
for _ in range(10): model(x)                      # warm-up: compilation, autotuning, allocator
torch.cuda.synchronize()
start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
times = []
for _ in range(50):
    start.record(); model(x); end.record()
    torch.cuda.synchronize(); times.append(start.elapsed_time(end))
times.sort(); print(f"p50 {times[25]:.2f} ms, p95 {times[47]:.2f} ms, peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
```

## Debugging a broken optimization

When the optimized model is worse than expected, do not guess — **localise**. Run the original and the optimized model on the same inputs, capture every layer’s output with hooks, and compare layer by layer. The layer where the error jumps is the culprit; keeping it (or its input) in higher precision usually confirms it.

```python
import torch, torch.nn as nn
torch.manual_seed(2)
layers = nn.Sequential(*[nn.Sequential(nn.Linear(256, 256), nn.GELU()) for _ in range(8)])
with torch.no_grad():                                             # layer 3 emits 4 huge channels that layer 4 reads
    layers[3][0].weight[:4] *= 40; layers[3][0].bias[:4] *= 40     # (the massive-activation pattern of Chapter 8)
    layers[4][0].weight[:, :4] /= 40
x = torch.randn(512, 256)

class FQ(nn.Module):                                              # fake-quant wrapper: W8 per channel, A8 per tensor (static)
    def __init__(self, lin, a_scale): super().__init__(); self.lin, self.a_scale = lin, a_scale
    def forward(self, x):
        xq = (x / self.a_scale).round().clamp(-127, 127) * self.a_scale
        s = self.lin.weight.abs().amax(1, keepdim=True) / 127
        return nn.functional.linear(xq, (self.lin.weight / s).round().clamp(-127, 127) * s, self.lin.bias)

def capture(model):
    outs = []
    hooks = [blk.register_forward_hook(lambda m, i, o: outs.append(o.detach())) for blk in model]
    with torch.no_grad(): model(x)
    for h in hooks: h.remove()
    return outs

ref = capture(layers)
ins = [x] + ref[:-1]
a_scales = [inp.abs().max() / 127 for inp in ins]                 # calibrated static activation scales

def build(keep_fp=()):
    return nn.Sequential(*[nn.Sequential(blk[0] if i in keep_fp else FQ(blk[0], a_scales[i]), blk[1]) for i, blk in enumerate(layers)])
sqnr = lambda a, b: (10 * torch.log10(a.pow(2).sum() / (a - b).pow(2).sum())).item()
q = capture(build())
print("layer-wise SQNR of the fully quantized model (dB):", [round(sqnr(r, o), 1) for r, o in zip(ref, q)])
for keep in [(), (4,), (3,)]:
    out = capture(build(keep))[-1]
    print(f"keep layer(s) {keep or 'none'} in FP -> final output SQNR {sqnr(ref[-1], out):5.1f} dB")
```

```text
layer-wise SQNR of the fully quantized model (dB): [38.6, 33.5, 32.8, 33.4, 19.7, 30.4, 41.2, 49.1]
keep layer(s) none in FP -> final output SQNR  49.1 dB
keep layer(s) (4,) in FP -> final output SQNR  52.7 dB
keep layer(s) (3,) in FP -> final output SQNR  49.1 dB
```

The sweep points straight at layer 4: its output SQNR collapses by more than 13 dB, every later layer inherits the damage, keeping layer 4 in FP restores the final output, and keeping its neighbour (layer 3) in FP does nothing. From there, the fix follows from *why* it is sensitive — here, outlier input channels under a static per-tensor activation scale, which per-token scales, smoothing, rotation or a higher-precision fallback would each address. Per-channel histograms of the offending tensor (the [weight-analysis](https://github.com/divine-benevolence/weight-analysis) repository has plotting tools for exactly this) usually make the cause obvious.

## Symptom → cause → fix

| Symptom | Likely cause | Fix |
|---|---|---|
| Accuracy fine on perplexity, broken on long context | KV cache quantization/eviction; RoPE’d key outliers | FP8 KV; per-channel or pre-RoPE key quantization; keep sinks; test RULER-style |
| One layer’s SQNR collapses, rest fine | outlier input channels; massive activations | per-token dynamic scales; SmoothQuant / rotation; keep that layer in FP8 (AutoQuantize) |
| Garbage outputs immediately | wrong scale export, layout or packing; BN not folded before calibration | compare against fake-quant model; check exporter version; re-export |
| Model fine in fake-quant, wrong on device | device uses different rounding, accumulator width or per-tensor-only scales | simulate with the vendor simulator; match granularity; check for overflow in INT16/INT24 accumulators |
| Quantized model *slower* than BF16 | unfused dequantization; no low-bit kernels for this shape; CPU fallback | profile kernels; use fused W4A16/FP8 kernels; fix unsupported ops; rebuild engine for the real shapes |
| Speculative decoding speed-up vanished after quantizing | drafter trained on the BF16 model | fine-tune the drafter against the quantized target |
| Pruned model fine on perplexity, poor on knowledge QA | facts lost with removed width/experts | prune with in-domain calibration; distil longer; prune less |
| Small accuracy drop that varies run to run | evaluation noise, sampling | paired comparison, fixed seeds, bootstrap CIs, larger eval sets |
| QAT diverges or oscillates | learning rate too high; observers not frozen; BN statistics drifting | lower LR; freeze observers/BN late; start from PTQ scales; distil |

<div class="callout practice"><span class="ct">A release checklist</span>
<p>(1) Same inputs through original and optimized model: mean and p99 KL, flip rate. (2) Task suite including long-context, reasoning, code and your domain — with paired CIs. (3) Performance at the real shapes: TTFT, TPOT p50/p95, throughput at SLA, peak memory. (4) Profiler trace showing fused kernels and no fallbacks. (5) The recipe, versions, calibration data and all of the above stored together for the next regression run.</p>
</div>

<div class="callout ponder"><span class="ct">Open question</span>
<p>KL to the original model measures “did it change”, not “did it get worse” — a quantized model can drift in harmless directions and look bad, or stay close on average and lose one crucial capability. What is the right distance between two language models for deployment decisions, and can it be estimated cheaply from a few thousand tokens?</p>
</div>

## Key Takeaways

- Compare the optimized and original models on the same inputs: mean and tail KL, top-1 flips; perplexity alone hides concentrated damage.
- Long context, reasoning, code and rare knowledge break first; evaluate the full deployed stack.
- Use paired bootstrap confidence intervals and report flips — small net differences are often noise, but changed answers are still changes.
- Report TTFT, TPOT and throughput at an SLA, at real shapes, after warm-up, with device synchronisation.
- Localise failures with a layer-wise SQNR sweep and bisection; fix the cause (outliers, granularity, kernels), not the symptom.

## Check Yourself

<details class="check"><summary>Why can perplexity rise by only a few percent while a capability is badly broken?</summary>
<p>Perplexity averages log-likelihood over all tokens; if the damage is concentrated in a small fraction of positions (a capability, a language, long-range retrieval), the average barely moves while those positions change their answers. KL tails and flip rates on targeted suites expose it.</p></details>
<details class="check"><summary>Why should benchmark comparisons between an original and an optimized model be paired?</summary>
<p>Both models answer the same items, so per-item outcomes are strongly correlated; a paired test (bootstrap over per-item differences, or McNemar’s test on discordant pairs) removes the item-difficulty variance and gives much tighter, correct intervals than comparing two independent accuracies.</p></details>
<details class="check"><summary>What does a layer-wise SQNR sweep tell you that the final output SQNR does not?</summary>
<p>Where the error enters. Error propagates and accumulates, so the final SQNR only says the model is damaged; the per-layer curve shows the layer where SQNR drops sharply, which is the one to fix (or keep in higher precision).</p></details>
<details class="check"><summary>A quantized model is accurate in your PyTorch fake-quant simulation but wrong on the NPU. Name three possible causes.</summary>
<p>The NPU uses per-tensor scales where you simulated per-channel; its accumulator is narrower (INT16/24) and overflows; its rounding mode or requantization differs; an op runs on a CPU fallback with different numerics; or the exporter wrote scales/zero-points or layouts incorrectly.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| A Comprehensive Evaluation of Quantized Instruction-Tuned LLMs | Lee et al., 2024 | [arXiv:2409.11055](https://arxiv.org/abs/2409.11055) | Which capabilities degrade first |
| Accuracy is Not All You Need | Dutta et al., NeurIPS 2024 | [arXiv:2407.09141](https://arxiv.org/abs/2407.09141) | Flips and KL beyond accuracy for compressed LLMs |
| RULER: What’s the Real Context Size of Your Long-Context LMs? | Hsieh et al., 2024 | [arXiv:2404.06654](https://arxiv.org/abs/2404.06654) | Long-context evaluation |
| An Introduction to the Bootstrap | Efron & Tibshirani, 1993 | [doi](https://doi.org/10.1201/9780429246593) | Bootstrap confidence intervals |
| Note on the sampling error of the difference between correlated proportions | McNemar, 1947 | [doi](https://doi.org/10.1007/BF02295996) | Paired test for flips |
| LM Evaluation Harness | EleutherAI | [github](https://github.com/EleutherAI/lm-evaluation-harness) | Standard LLM evaluation |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | Debugging workflow for quantized models |

---

**Next:** [Chapter 23 — Crossing Over](23_cross_over.md): which LLM methods work on CNNs, which CNN methods live on in LLMs, and what we measured.

[← Back to Contents](./README.md)
