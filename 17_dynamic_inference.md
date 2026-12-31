---
title: "Dynamic Inference"
description: "Spending compute per input instead of per model: early exit and dynamic depth (BranchyNet, CALM, LayerSkip, Mixture-of-Depths), token pruning and merging for vision transformers (ToMe, EViT, DynamicViT), speculative decoding (EAGLE-3, Medusa, MTP) with its acceptance arithmetic, and KV-cache eviction (StreamingLLM, H2O, SnapKV)."
techniques: [earlyexit, tome, specdec, kvevict, featcache]
related:
  - { id: langmod-spec, why: "Decoding strategies and speculative decoding in depth." }
  - { id: langmod-kv, why: "KV-cache eviction and compression for long contexts." }
  - { id: vision, why: "Vision transformers, where token merging applies." }
---

[← Back to Contents](./README.md)

# Dynamic Inference

> **The one-sentence version:** Most inputs are easier than the worst case the network was sized for, so you can stop early, drop or merge redundant tokens, guess several tokens and verify them at once, or forget the cache entries attention no longer uses — and each of these saves the most exactly where batching and static compilers save the least.

Every technique so far makes the model cheaper for *every* input. Dynamic inference makes it cheaper for *each* input, by adapting the work to the input’s difficulty. The price is irregularity: shapes and control flow vary at run time, which is hard for batched GPU serving and static NPU compilers. The most successful dynamic method of the 2020s — speculative decoding — succeeded precisely because it turns irregular work back into regular, batched verification.

## Early exit and dynamic depth

{% include spec.html id="earlyexit" %}

Attach a small classifier (an **exit**) after some intermediate layers and stop as soon as one is confident enough. **BranchyNet** (2016) did it for CNNs; **DeeBERT** (2020) for BERT; **CALM** (Schuster et al., 2022) for generative transformers, exiting *per token* with confidence measures calibrated so that the full model’s output is matched with a guaranteed probability. Exited tokens still need KV entries for later layers, which CALM copies from the exit layer’s hidden state — one of the reasons early exit is hard in decoders.

Three refinements made dynamic depth practical for LLMs:

- **LayerSkip** (Elhoushi et al., 2024): train with layer dropout (higher rates for later layers) and an early-exit loss at every layer, so early layers produce usable predictions; at inference, use the first layers as a **draft model** and the remaining layers to verify — *self-speculative* decoding with a shared KV cache and no second model.
- **Mixture-of-Depths** (Raposo et al., 2024): a router picks the top-k tokens (e.g. 12.5 %) that go through each block; the rest skip it via the residual. Compute per forward pass is fixed (so batching works) while compute per token varies.
- **Self-distillation** (Chapter 11) trains the exits.

```python
import numpy as np
rng = np.random.default_rng(0)
N, L, C = 20000, 12, 10
difficulty = rng.beta(2, 5, N)                                 # most inputs are easy
y = rng.integers(0, C, N)
def exit_logits(layer):                                        # deeper exits see a cleaner signal; hard inputs need depth
    signal = 6 * np.clip((layer + 1) / L - difficulty, 0, 1)[:, None] * np.eye(C)[y]
    return signal + rng.standard_normal((N, C))
exits = [exit_logits(l) for l in range(L)]
softmax = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
probs = [softmax(z) for z in exits]
for thr in (0.99, 0.9, 0.8, 0.6):
    depth = np.full(N, L - 1)
    for l in range(L - 1, -1, -1):                              # earliest exit whose confidence clears the threshold
        depth = np.where(probs[l].max(1) >= thr, l, depth)
    pred = np.array([exits[d][i].argmax() for i, d in enumerate(depth)])
    print(f"threshold {thr:.2f}: accuracy {np.mean(pred == y):.3f} | mean layers {depth.mean() + 1:5.2f} of {L} ({L / (depth.mean() + 1):.2f}x fewer)")
print(f"always full depth : accuracy {np.mean(exits[-1].argmax(1) == y):.3f}")
```

```text
threshold 0.99: accuracy 0.964 | mean layers 11.99 of 12 (1.00x fewer)
threshold 0.90: accuracy 0.965 | mean layers 11.24 of 12 (1.07x fewer)
threshold 0.80: accuracy 0.964 | mean layers 10.27 of 12 (1.17x fewer)
threshold 0.60: accuracy 0.865 | mean layers  8.03 of 12 (1.49x fewer)
always full depth : accuracy 0.964
```

On this synthetic difficulty distribution, a well-calibrated threshold (0.8) saves about 15 % of the layers at no accuracy cost, and a looser one trades accuracy for more. Real gains depend on how skewed difficulty is — CALM reported up to about 3× on some generation tasks — and on whether the system can exploit per-token depth at all: in a batch, the slowest token sets the pace unless the scheduler regroups work.

<details class="walk" id="walk-earlyexit" data-walk="net/earlyexit"><summary>Early exit: stop when the answer is clear</summary></details>

## Token pruning and merging

{% include spec.html id="tome" %}

A vision transformer processes every patch at every layer, but neighbouring patches of sky or wall carry nearly the same information, and attention to background patches fades with depth. Removing or combining tokens shrinks every subsequent matmul and the quadratic attention:

- **ToMe** (Bolya et al., 2022) **merges** the $r$ most similar token pairs in every block by **bipartite soft matching** — split tokens into two alternating sets, connect each token in A to its most similar token in B (cosine similarity of attention keys), keep the $r$ strongest edges, and average each matched pair (weighted by how many original patches each already represents). Training-free, and reported to double ViT-L throughput for about 0.2–0.3 % top-1. ToMe for Stable Diffusion applies the same idea to diffusion U-Nets.
- **EViT** keeps the tokens the class token attends to most and fuses the rest into one; **DynamicViT** learns a lightweight predictor that drops tokens progressively.

<figure class="algo" data-fig="tome" data-intro="ToMe’s bipartite soft matching, applied between attention and MLP in every block.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Token merging (ToMe) in one block</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>tokens X (N × d), their keys K (N × d_k), sizes s (patches each token represents), merge count r</div>
<ol class="algo-lines">
<li data-s="0" data-note="N tokens enter the block (after attention). The class token is never merged.">N tokens after attention</li>
<li data-s="1" data-note="Alternate assignment into two sets is cheap and keeps merges spatially spread out.">A ← tokens 0, 2, 4, … ;  B ← tokens 1, 3, 5, …</li>
<li data-s="2" data-note="Cosine similarity of keys (they summarise what each token contains); each A token’s best match in B.">for a in A: best[a] ← argmax_b cos(K_a, K_b)</li>
<li data-s="2" data-note="Keep the r most similar edges — the r best merges this block.">E ← top-r of {(a, best[a])} by similarity</li>
<li data-s="3" data-note="Merge by size-weighted average; the merged token now represents s_a + s_b patches. ‘Proportional attention’ adds log s to attention logits so merged tokens keep their weight.">X_b ← (s_a X_a + s_b X_b) / (s_a + s_b) ;  s_b ← s_a + s_b ;  drop a</li>
<li data-s="3" data-note="N − r tokens go into the MLP and the next block. With r per block, tokens fall linearly with depth.">continue with N − r tokens</li>
</ol>
<div class="algo-sig"><b>out</b>N − r tokens, each with a size; every later matmul and attention is smaller</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import numpy as np
rng = np.random.default_rng(1)

def tome_merge(X, s, r):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    A, B = np.arange(0, len(X), 2), np.arange(1, len(X), 2)
    sim = Xn[A] @ Xn[B].T
    best_b, best_sim = sim.argmax(1), sim.max(1)
    merge_a = A[np.argsort(-best_sim)[:r]]                       # r strongest edges
    X, s = X.copy(), s.copy(); keep = np.ones(len(X), bool)
    for a in merge_a:
        b = B[best_b[a // 2]]
        X[b] = (s[a] * X[a] + s[b] * X[b]) / (s[a] + s[b]); s[b] += s[a]; keep[a] = False
    return X[keep], s[keep]

# 196 patch tokens from an image that is mostly smooth background with a few distinct objects
centres = rng.standard_normal((12, 64))
X = centres[rng.choice(12, 196, p=np.r_[0.5, 0.2, np.full(10, 0.03)])] + 0.15 * rng.standard_normal((196, 64))
s = np.ones(196); counts = [196]
for block in range(12):
    X, s = tome_merge(X, s, r=8); counts.append(len(X))
attn_cost = sum(n * n for n in counts[:-1]) / (12 * 196 * 196); mlp_cost = sum(counts[:-1]) / (12 * 196)
print("tokens per block:", counts)
print(f"relative MLP/linear cost {mlp_cost:.2f}, relative attention cost {attn_cost:.2f}; total patches still represented: {s.sum():.0f}")
```

```text
tokens per block: [196, 188, 180, 172, 164, 156, 148, 140, 132, 124, 116, 108, 100]
relative MLP/linear cost 0.78, relative attention cost 0.62; total patches still represented: 196
```

<details class="walk" id="walk-tome" data-walk="net/tome"><summary>Token merging: join the patches that say the same</summary></details>

## Speculative decoding

{% include spec.html id="specdec" %}

Autoregressive decoding is memory-bound: generating one token reads every weight once, and reading them to score *five* candidate tokens in parallel costs almost the same. **Speculative decoding** (Leviathan et al., 2023; Chen et al., 2023) exploits that: a cheap **drafter** proposes $k$ tokens; the target model scores all of them in **one** forward pass; a modified rejection-sampling rule accepts a prefix and samples one corrected token, so the output distribution is **exactly** the target model’s.

<figure class="algo" data-fig="spec" data-intro="One step of speculative sampling. The acceptance rule is what makes the output distribution identical to sampling from the target directly.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Speculative sampling (one step)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>prefix x, target p(·|·), drafter q(·|·), draft length k</div>
<ol class="algo-lines">
<li data-s="1" data-note="The drafter — a small model, extra heads (Medusa), a feature-level head on the target’s hidden states (EAGLE), MTP heads, or the target’s own early layers (LayerSkip) — proposes k tokens autoregressively.">for i ← 1 … k: x̃ᵢ ~ q(· | x, x̃<ᵢ)</li>
<li data-s="2" data-note="One target forward pass over all k positions gives k+1 next-token distributions — about the cost of one normal decode step when memory-bound.">p₁ … p_{k+1} ← target(x, x̃₁ … x̃_k) <i>▷ one pass</i></li>
<li data-s="3" data-note="Accept each drafted token with probability min(1, p/q). Tokens the target likes at least as much as the drafter are always kept.">for i ← 1 … k: accept x̃ᵢ with prob min(1, pᵢ(x̃ᵢ) / qᵢ(x̃ᵢ)); stop at first reject</li>
<li data-s="3" data-note="On rejection, sample from the residual distribution norm(max(0, p − q)): it supplies exactly the probability mass the drafter under-proposed. This makes the result an exact sample from p.">on reject at i: x ← x + x̃<ᵢ + sample(norm(max(0, pᵢ − qᵢ)))</li>
<li data-s="3" data-note="If all k were accepted, the (k+1)-th distribution gives one bonus token for free.">if all accepted: x ← x + x̃₁…x̃_k + sample(p_{k+1})</li>
</ol>
<div class="algo-sig"><b>out</b>between 1 and k+1 new tokens per target forward pass, distributed exactly as the target</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import numpy as np
rng = np.random.default_rng(2)
V = 6
p = np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04])          # target next-token distribution
q = np.array([0.20, 0.35, 0.05, 0.25, 0.10, 0.05])          # a mediocre drafter

def speculative_token():
    x = rng.choice(V, p=q)
    if rng.random() < min(1, p[x] / q[x]): return x, True
    resid = np.maximum(p - q, 0); return rng.choice(V, p=resid / resid.sum()), False
samples, acc = zip(*(speculative_token() for _ in range(200_000)))
freq = np.bincount(samples, minlength=V) / len(samples)
print("target p        :", np.round(p, 3))
print("speculative freq:", np.round(freq, 3), f"| acceptance rate {np.mean(acc):.3f} (theory 1 - TV(p, q) = {1 - 0.5 * np.abs(p - q).sum():.3f})")

print("\nexpected tokens per target pass E = (1 - a^(k+1)) / (1 - a), and speed-up with drafter cost c = 0.05 per token")
for a in (0.6, 0.75, 0.9):
    row = []
    for k in (2, 4, 8):
        E = (1 - a ** (k + 1)) / (1 - a); row.append(f"k={k}: {E:4.2f} tok, {E / (1 + 0.05 * k):4.2f}x")
    print(f"acceptance {a:.2f} | " + " | ".join(row))
```

```text
target p        : [0.4  0.25 0.15 0.1  0.06 0.04]
speculative freq: [0.4   0.251 0.15  0.099 0.06  0.04 ] | acceptance rate 0.700 (theory 1 - TV(p, q) = 0.700)

expected tokens per target pass E = (1 - a^(k+1)) / (1 - a), and speed-up with drafter cost c = 0.05 per token
acceptance 0.60 | k=2: 1.96 tok, 1.78x | k=4: 2.31 tok, 1.92x | k=8: 2.47 tok, 1.77x
acceptance 0.75 | k=2: 2.31 tok, 2.10x | k=4: 3.05 tok, 2.54x | k=8: 3.70 tok, 2.64x
acceptance 0.90 | k=2: 2.71 tok, 2.46x | k=4: 4.10 tok, 3.41x | k=8: 6.13 tok, 4.38x
```

The acceptance rate per token is $1 - \mathrm{TV}(p, q)$, so the whole game is a **drafter that agrees with the target**. Separate small models (same tokenizer) were the first drafters; **Medusa** (2024) added extra decoding heads to the target with tree-structured verification; **EAGLE** drafts at the *feature* level from the target’s own hidden states, and **EAGLE-3** (2025) drops the feature-prediction constraint and fuses low-, mid- and high-level features with “training-time test”, reporting up to 6.5× speed-up; **EAGLE 3.1** (2026) refined it jointly with vLLM. DeepSeek-V3’s **multi-token prediction** heads serve as built-in drafters. By 2026 EAGLE-3-style drafters ship in vLLM, SGLang and TensorRT-LLM, and tools such as SpecForge and ModelOpt train them for new models.

**2026: draft a whole block at once.** EAGLE drafters are still autoregressive, so a longer draft costs more passes. **DFlash** (ICML 2026) uses a small *block diffusion* model that fills in all draft tokens in one pass, conditioned on the target’s hidden states. The authors report over 6× against plain decoding and up to 2.5× over EAGLE-3. NVIDIA reports a smaller advantage, about 1.5× over EAGLE-3 at high interactivity on Blackwell, and lists support in vLLM, SGLang and TensorRT-LLM. The output is still exactly the target’s. Measure on your own prompts: acceptance varies a lot between code, math and chat.

<div class="callout stack"><span class="ct">Stacks with quantization</span>
<p>Speculative decoding multiplies with every quantization in this atlas: the target is cheaper per pass and the drafter is cheaper still. Train (or fine-tune) the drafter against the <em>quantized</em> target — acceptance depends on agreement with the model you serve — and quantize the drafter too; it is entirely memory-bound. Gains shrink at large batch, where the target is already compute-bound.</p>
</div>

<div class="lab" data-lab="spec" id="lab-spec"><noscript>Interactive lab: Speculative decoding: acceptance, draft length and draft cost, and the best number of guesses.</noscript></div>

<details class="walk" id="walk-specdec" data-walk="net/specdec"><summary>Speculative decoding: guess with a small model, check with the large one</summary></details>

## KV-cache eviction and compression

{% include spec.html id="kvevict" %}

Attention over a long context does not use most of the cache: the softmax concentrates on a few positions. Evicting the rest bounds memory and traffic:

- **StreamingLLM** (Xiao et al., 2023) found that models dump attention on the first few tokens — **attention sinks** — regardless of content; keeping those 4 tokens plus a recent window lets a model stream indefinitely, where a pure sliding window collapses.
- **H2O** (Zhang et al., 2023) keeps **heavy hitters** — tokens with the largest accumulated attention — plus recent tokens.
- **SnapKV** (Li et al., 2024) selects, per head, the prompt positions that an **observation window** at the end of the prompt attends to, compressing long prompts once before decoding.

```python
import numpy as np
rng = np.random.default_rng(3)
T, d, budget = 4096, 64, 256
K = rng.standard_normal((T, d)); V = rng.standard_normal((T, d))
q = rng.standard_normal(d)
logits = K @ q / np.sqrt(d)
logits[:4] += 9                                             # attention sinks at the start
heavy = rng.choice(np.arange(4, T - 200), 40, replace=False); logits[heavy] += 4   # a few content heavy-hitters
def attend(idx):
    w = np.exp(logits[idx] - logits[idx].max()); w /= w.sum(); return w @ V[idx]
full = attend(np.arange(T))
rel = lambda o: np.linalg.norm(o - full) / np.linalg.norm(full)
window = np.arange(T - budget, T)
sink_window = np.r_[np.arange(4), np.arange(T - budget + 4, T)]
h2o = np.r_[np.argsort(-logits)[: budget // 2], np.arange(T - budget // 2, T)]
print(f"KV budget {budget} of {T} tokens: output error  recent window {rel(attend(window)):.3f} | "
      f"sinks + window {rel(attend(sink_window)):.3f} | heavy hitters + window {rel(attend(np.unique(h2o))):.3f}")
```

```text
KV budget 256 of 4096 tokens: output error  recent window 1.005 | sinks + window 0.427 | heavy hitters + window 0.211
```

Eviction composes with KV quantization (Chapter 8: fewer tokens × fewer bits) and with architectural KV reduction (GQA/MLA, Chapter 16). Its risk is task-dependent: retrieval of a needle placed early in a long document is exactly what eviction can delete — test long-context retrieval, not just perplexity.

<div class="callout ponder"><span class="ct">Open question</span>
<p>Speculative decoding is exact; early exit, token merging and KV eviction are approximations. Could the verify-then-accept trick be extended to them — cheap approximate computation, verified in parallel by the full model, with an exactness guarantee?</p>
</div>

<details class="walk" id="walk-kvevict" data-walk="net/kvevict"><summary>KV eviction: forget the tokens nobody looks at</summary></details>

## Feature caching in diffusion models

{% include spec.html id="featcache" %}

A sampler runs the same network 30 to 50 times on a slowly changing input. Between neighbouring steps the deep, coarse features hardly change. **DeepCache** (Ma et al., 2024) uses the U-Net’s skip connections: recompute only the shallow layers and reuse the deep branch from an earlier step. **TeaCache** (Liu et al., 2024) works for diffusion transformers. It estimates from the timestep embedding how much the output will change, adds these estimates up, and recomputes only when the sum passes a threshold.

```python
import numpy as np
rng = np.random.default_rng(0); T, d = 50, 256
A, B = rng.standard_normal((d, d)) / np.sqrt(d), rng.standard_normal((d, d)) / np.sqrt(d)
t = np.linspace(0, 1, T); path = np.outer(np.cos(1.5 * t ** 2), rng.standard_normal(d)) + np.outer(np.sin(1.5 * t ** 2), rng.standard_normal(d))
deep = lambda x: np.tanh(B @ np.tanh(A @ x) * 2)                      # the expensive part
full = np.array([deep(x) for x in path]); rel = lambda o: np.linalg.norm(o - full) / np.linalg.norm(full)
def every(k): return np.array([full[i - i % k] for i in range(T)]), int(np.ceil(T / k))
def threshold(th):
    out, acc, ref, n = [], np.inf, None, 0
    for i in range(T):
        if i: acc += np.linalg.norm(path[i] - path[i - 1]) / np.linalg.norm(path[i - 1])   # cheap estimate from the input alone
        if acc > th: ref, acc, n = full[i], 0.0, n + 1
        out.append(ref)
    return np.array(out), n
for name, (o, n) in (("every 3rd step", every(3)), ("change threshold", threshold(.09))):
    print(f"{name:17s} deep evaluations {n}/{T}  feature error {rel(o):.3f}")
```

```text
every 3rd step    deep evaluations 17/50  feature error 0.057
change threshold  deep evaluations 16/50  feature error 0.049
```

The input drifts slowly at first and faster later. A fixed interval wastes work early and falls behind late; the threshold spends its evaluations where change happens. Reported speed-ups are about 2× for long samplers without retraining. Caching competes with step distillation ([Chapter 11](11_distillation.md)): with only four steps left there is nothing similar enough to reuse.

<details class="walk" id="walk-featcache" data-walk="net/featcache"><summary>Feature caching in diffusion: reuse what hardly changes</summary></details>

## Crossing over: the same four ideas in vision and language

| Idea | In CNNs and vision | In LLMs |
|---|---|---|
| Stop early when sure | BranchyNet (2016), MSDNet: a classifier after each stage | LayerSkip, CALM: exit per token. LayerSkip then *verifies* with the full model, so the output is preserved |
| Drop or merge inputs | ToMe for ViTs; region skipping for CNNs | visual-token pruning in vision-language models; prompt compression |
| Reuse the past | DeepCache; feature propagation between video frames | KV cache, prefix caching |
| Guess, then check | a small detector proposes and a large one runs only on uncertain frames | speculative decoding |

The most useful transfer is the last row. A *cascade* in vision accepts the small model’s answer when it is confident, which can change results. Speculative decoding checks every guess and changes nothing. Where wrong answers are expensive, design the cascade like speculation: always verify, and make verification cheap by batching it.

## Key Takeaways

- Dynamic inference adapts compute per input; irregularity is its cost on batched and compiled systems.
- Early exit needs calibrated confidence and trained exits; LayerSkip turns early layers into a self-speculative drafter; Mixture-of-Depths keeps per-batch compute fixed.
- ToMe merges similar tokens training-free and roughly halves ViT cost; attention cost falls quadratically with tokens.
- Speculative decoding is lossless: acceptance per token is 1 − TV(p, q), and expected tokens per pass is (1 − αᵏ⁺¹)/(1 − α).
- KV eviction must keep attention sinks; heavy hitters and observation windows keep what attention uses.
- Diffusion features change slowly between steps: reuse the deep ones, and refresh on estimated change rather than on a fixed interval.

## Check Yourself

<details class="check"><summary>Why does verifying k drafted tokens cost about the same as generating one token?</summary>
<p>Decode is memory-bound: the cost is reading all the weights (and the KV cache) once. Scoring k+1 positions in one pass reads them once too; the extra arithmetic is small until k is large enough (or the batch big enough) to become compute-bound.</p></details>
<details class="check"><summary>A drafter is accepted with probability 0.8 per token and drafts k = 4. How many tokens per target pass on average?</summary>
<p>E = (1 − 0.8⁵)/(1 − 0.8) = (1 − 0.32768)/0.2 ≈ 3.36 tokens.</p></details>
<details class="check"><summary>Why is the residual distribution norm(max(0, p − q)) the right one to sample on rejection?</summary>
<p>The probability of producing token x via acceptance is q(x)·min(1, p(x)/q(x)) = min(q(x), p(x)). The missing mass for each x is p(x) − min(q(x), p(x)) = max(0, p(x) − q(x)); sampling the rejection case from that (normalised) residual makes the total probability exactly p(x).</p></details>
<details class="check"><summary>Why does a pure sliding-window KV cache break streaming generation while sinks + window does not?</summary>
<p>Softmax attention needs somewhere to put probability mass when no token is relevant; models learn to dump it on the first tokens (attention sinks). Evicting them shifts that mass onto arbitrary recent tokens and corrupts every attention output; keeping the few sink tokens preserves the learned behaviour.</p></details>
<details class="check"><summary>ToMe merges 8 tokens per block over 12 blocks from 197 tokens. Roughly how much do the attention FLOPs fall?</summary>
<p>Token counts fall linearly from 197 to about 101. Attention cost ∝ N², so averaged over blocks it falls to roughly 0.6 of the original; linear layers (∝ N) fall to roughly 0.78 — the code above computes 0.62 and 0.78 for 196 tokens — before the small merging overhead.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| BranchyNet | Teerapittayanon et al., ICPR 2016 | [arXiv:1709.01686](https://arxiv.org/abs/1709.01686) | Early exits |
| DeeBERT | Xin et al., ACL 2020 | [arXiv:2004.12993](https://arxiv.org/abs/2004.12993) | Early exit for BERT |
| Confident Adaptive Language Modeling (CALM) | Schuster et al., NeurIPS 2022 | [arXiv:2207.07061](https://arxiv.org/abs/2207.07061) | Per-token early exit with calibration |
| LayerSkip | Elhoushi et al., ACL 2024 | [arXiv:2404.16710](https://arxiv.org/abs/2404.16710) | Layer dropout, self-speculative decoding |
| Mixture-of-Depths | Raposo et al., 2024 | [arXiv:2404.02258](https://arxiv.org/abs/2404.02258) | Token routing through blocks |
| Token Merging: Your ViT but Faster | Bolya et al., ICLR 2023 | [arXiv:2210.09461](https://arxiv.org/abs/2210.09461) | ToMe |
| EViT | Liang et al., ICLR 2022 | [arXiv:2202.07800](https://arxiv.org/abs/2202.07800) | Attentive-token keeping |
| DynamicViT | Rao et al., NeurIPS 2021 | [arXiv:2106.02034](https://arxiv.org/abs/2106.02034) | Learned token sparsification |
| Fast Inference from Transformers via Speculative Decoding | Leviathan, Kalman & Matias, ICML 2023 | [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) | Speculative decoding, expected tokens |
| Accelerating LLM Decoding with Speculative Sampling | Chen et al., 2023 | [arXiv:2302.01318](https://arxiv.org/abs/2302.01318) | Speculative sampling |
| Medusa | Cai et al., ICML 2024 | [arXiv:2401.10774](https://arxiv.org/abs/2401.10774) | Multiple decoding heads, tree attention |
| EAGLE-3 | Li et al., 2025 | [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) | Training-time test, feature fusion |
| EAGLE 3.1 | EAGLE team, vLLM & TorchSpec, May 2026 | [vllm.ai](https://vllm.ai/blog/2026-05-26-eagle-3-1) | 2026 refinement |
| Efficient Streaming Language Models with Attention Sinks | Xiao et al., ICLR 2024 | [arXiv:2309.17453](https://arxiv.org/abs/2309.17453) | Attention sinks |
| H2O: Heavy-Hitter Oracle | Zhang et al., NeurIPS 2023 | [arXiv:2306.14048](https://arxiv.org/abs/2306.14048) | Heavy-hitter eviction |
| SnapKV | Li et al., NeurIPS 2024 | [arXiv:2404.14469](https://arxiv.org/abs/2404.14469) | Observation-window selection |
| DeepCache | Ma et al., CVPR 2024 | [arXiv:2312.00858](https://arxiv.org/abs/2312.00858) | Reusing deep U-Net features |
| TeaCache | Liu et al., 2024 | [arXiv:2411.19108](https://arxiv.org/abs/2411.19108) | Timestep-aware caching for DiTs |
| DFlash: Block Diffusion for Flash Speculative Decoding | ICML 2026 | [arXiv:2602.06036](https://arxiv.org/abs/2602.06036) | Drafting a block in one pass |
| Boost Inference Performance up to 15x on Blackwell using DFlash | NVIDIA, 2026 | [blog](https://developer.nvidia.com/blog/boost-inference-performance-up-to-15x-on-nvidia-blackwell-using-dflash-speculative-decoding/) | Vendor measurements, engine support |

---

**Next:** [Chapter 18 — Graph Optimization & Compilers](18_graph_optimization.md) — the same math, fewer wasted cycles: folding, fusion, layouts, memory planning and auto-tuning.

[← Back to Contents](./README.md)
