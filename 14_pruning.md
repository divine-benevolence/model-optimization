---
title: "Pruning"
description: "Deciding what to remove: magnitude and gradual magnitude pruning, Hessian-based OBD/OBS, movement pruning, the lottery ticket hypothesis, one-shot LLM pruning with SparseGPT (implemented) and Wanda, channel pruning, structured LLM width/depth pruning with distillation (Minitron, ShortGPT, SliceGPT), and MoE expert pruning (REAP)."
techniques: [magprune, obs, movement, lth, sparsegpt, wanda, chanprune, llmstruct, expertprune, depgraph, amc]
related:
  - { id: langmod-moe, why: "Mixture-of-experts routing — the structure expert pruning removes from." }
  - { id: langmod-kd, why: "The distillation that recovers pruned models." }
---

[← Back to Contents](./README.md)

# Pruning

> **The one-sentence version:** A pruning method is a score (how much the loss rises if this weight, channel, layer or expert disappears) plus a schedule (all at once or gradually) plus a recovery (weight updates, retraining or distillation) — and the best scores look at activations and curvature, not just at weight magnitude.

Chapter 13 described which *patterns* of zeros hardware can exploit. This chapter is about choosing *which* elements to zero — single weights for unstructured and N:M masks, whole channels, heads, layers and experts for structured pruning — and about recovering the accuracy afterwards.

## Pruning criteria

| Criterion | Score for removing w | Needs | Good at | Fails when |
|---|---|---|---|---|
| Magnitude | $\Vert w\Vert$ | nothing | simple, strong baseline with retraining | inputs have very different scales |
| Gradient / Taylor | $\Vert w\,\partial\mathcal{L}/\partial w\Vert$ | a backward pass | first-order loss change | near convergence (g ≈ 0) |
| Hessian (OBD/OBS) | $w^2 / (2[H^{-1}]_{ww})$ | curvature | one-shot accuracy | Hessian too big — needs approximations |
| Movement | $-\sum_t w\,\partial\mathcal{L}/\partial w$ | fine-tuning | transfer learning, high sparsity | no fine-tuning budget |
| Activation-aware (Wanda) | $\Vert w\Vert\cdot\Vert x\Vert$ | one forward pass | LLMs with outlier features | — |
| Structural (channels, heads, layers, experts) | aggregated importance | activations or BN γ | real speed on any hardware | without recovery training |

## Magnitude pruning and the GMP schedule

{% include spec.html id="magprune" %}

Remove the smallest weights, retrain, repeat. Han et al. (2015) reported 9× (AlexNet) and 13× (VGG-16) fewer parameters without accuracy loss with this loop. **Gradual magnitude pruning** (Zhu & Gupta, 2017) turns it into a schedule inside a single training run, raising sparsity from $s_i$ to $s_f$ over $n$ pruning steps:

$$s_t = s_f + (s_i - s_f)\left(1 - \frac{t - t_0}{n\,\Delta t}\right)^3,$$

pruning fast early, when there are many redundant weights, and slowly near the end. Their headline finding still guides practice: at equal memory, a **large sparse** model beats a **small dense** one.

```python
s_i, s_f, n_steps = 0.0, 0.9, 10
for k in range(n_steps + 1):
    s = s_f + (s_i - s_f) * (1 - k / n_steps) ** 3
    print(f"step {k:2d}: sparsity {s:5.1%} " + "#" * int(round(40 * s)))
```

```text
step  0: sparsity  0.0% 
step  1: sparsity 24.4% ##########
step  2: sparsity 43.9% ##################
step  3: sparsity 59.1% ########################
step  4: sparsity 70.6% ############################
step  5: sparsity 78.8% ################################
step  6: sparsity 84.2% ##################################
step  7: sparsity 87.6% ###################################
step  8: sparsity 89.3% ####################################
step  9: sparsity 89.9% ####################################
step 10: sparsity 90.0% ####################################
```

<details class="walk" id="walk-magprune" data-walk="prune/magprune"><summary>Magnitude pruning with a gradual schedule</summary></details>

## Optimal Brain Damage and Optimal Brain Surgeon

{% include spec.html id="obs" %}

Expand the loss around a trained minimum: $\delta\mathcal{L} \approx \tfrac12\,\delta w^\top H\,\delta w$. **OBD** (LeCun et al., 1989) assumes a diagonal Hessian and scores weight $q$ by $\tfrac12 H_{qq} w_q^2$. **OBS** (Hassibi & Stork, 1993) keeps the full Hessian: removing $w_q$ *and optimally adjusting all the other weights* costs

$$\delta\mathcal{L}_q = \frac{w_q^2}{2\,[H^{-1}]_{qq}},\qquad \delta w = -\frac{w_q}{[H^{-1}]_{qq}}\,H^{-1} e_q.$$

The second formula is the important one: the survivors are *updated* to compensate. OBS is the ancestor of GPTQ (the same update with rounding instead of zeroing) and of SparseGPT. The Optimal BERT Surgeon (Kurtic et al., 2022) scaled it to BERT with block-diagonal Fisher approximations.

```python
import numpy as np
rng = np.random.default_rng(0)
d, n = 64, 2048
latent = rng.standard_normal((12, n)); X = rng.standard_normal((d, 12)) @ latent + 0.2 * rng.standard_normal((d, n))
w = rng.standard_normal(d) * 0.1
H = 2 * X @ X.T / n                                            # Hessian of the layer loss ||w^T X - w'^T X||^2 / n
loss = lambda v: np.mean(((w - v) @ X) ** 2)

def prune(w, k, method):
    v, alive, Hinv = w.copy(), np.ones(d, bool), np.linalg.inv(H + 1e-4 * np.eye(d))
    for _ in range(k):
        idx = np.flatnonzero(alive)
        if method == "magnitude": q = idx[np.argmin(np.abs(v[idx]))]; v[q] = 0
        else:
            Hi = np.linalg.inv(H[np.ix_(idx, idx)] + 1e-4 * np.eye(len(idx)))     # H^-1 restricted to survivors
            scores = v[idx] ** 2 / (2 * np.diag(Hi)); j = np.argmin(scores); q = idx[j]
            v[idx] -= v[q] / Hi[j, j] * Hi[:, j]                                       # OBS update of survivors
            v[q] = 0
        alive[q] = False
    return v
for frac in (0.25, 0.5, 0.75):
    k = int(frac * d)
    print(f"prune {frac:.0%}: output MSE  magnitude {loss(prune(w, k, 'magnitude')):.5f} | OBS {loss(prune(w, k, 'obs')):.5f}")
```

```text
prune 25%: output MSE  magnitude 0.13359 | OBS 0.00051
prune 50%: output MSE  magnitude 0.75024 | OBS 0.00324
prune 75%: output MSE  magnitude 3.87332 | OBS 0.01307
```

<details class="walk" id="walk-obs" data-walk="prune/obs"><summary>Optimal Brain Damage and Optimal Brain Surgeon: ask the curvature</summary></details>

## Movement pruning

{% include spec.html id="movement" %}

Magnitude pruning asks which weights are small *now*. During fine-tuning on a new task, what matters is which weights are *moving toward zero*. **Movement pruning** (Sanh et al., 2020) accumulates the score $S = -\sum_t w\,\partial\mathcal{L}/\partial w$ — positive when a weight and its gradient have opposite signs, i.e. when training is growing it — and prunes the lowest scores. In transfer learning at high sparsity it clearly beats magnitude, which tends to keep weights that were large in pre-training but irrelevant to the task. Its block variant produces block-sparse BERT models with real speed-ups (Chapter 13).

<details class="walk" id="walk-movement" data-walk="prune/movement"><summary>Movement pruning: keep the weights that are growing</summary></details>

## The lottery ticket hypothesis

{% include spec.html id="lth" %}

Frankle & Carbin (2019) found that dense networks contain sparse subnetworks — “winning tickets” — that, trained **in isolation from their original initialisation**, match the full network’s accuracy. The procedure that finds them, iterative magnitude pruning with rewinding, is expensive (train to convergence for every round), so LTH is less a compression technique than an explanation: it suggests the dense network’s job during training is partly to *find* a good sparse structure. For larger networks, tickets exist only when rewinding to an early point in training (a few % in), not to initialisation (Frankle et al., 2019).

<figure class="algo" data-intro="Iterative magnitude pruning with rewinding — how winning tickets are found.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Finding a lottery ticket (IMP with rewinding)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>network f(x; W), rewind step k, prune fraction p per round (e.g. 20 %), rounds R</div>
<ol class="algo-lines">
<li data-note="Train briefly and save the weights at step k (k = 0 for small networks; a few % of training for large ones).">train k steps; W_k ← W ;  m ← 1</li>
<li data-note="Each round removes a fraction of the remaining weights: sparsity after R rounds is 1 − (1−p)^R.">for r ← 1 … R:</li>
<li class="i1" data-note="Train the masked network to convergence.">train f(x; m ⊙ W) to completion</li>
<li class="i1" data-note="Prune the smallest surviving weights by magnitude (globally or per layer).">m ← m ⊙ (|W| above the p-quantile of surviving |W|)</li>
<li class="i1" data-note="The key step: reset surviving weights to their values at step k, not to random.">W ← W_k <i>▷ rewind</i></li>
<li data-note="The ticket: a mask and an early-training initialisation that trains to full accuracy on its own.">return (m, W_k)</li>
</ol>
<div class="algo-sig"><b>out</b>a sparse subnetwork that trains to full accuracy from W_k</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

<details class="walk" id="walk-lth" data-walk="prune/lth"><summary>The lottery ticket: train, prune, rewind</summary></details>

## One-shot LLM pruning: SparseGPT

{% include spec.html id="sparsegpt" %}

Retraining a 175 B model after pruning is out of reach. **SparseGPT** (Frantar & Alistarh, 2023) applies OBS layer by layer with the GPTQ machinery of Chapter 7: process columns left to right with the Cholesky factor of $H^{-1}$, choose the mask **adaptively per block of 128 columns** (score $w^2/[U]_{jj}^2$), zero the pruned weights and push their error onto the not-yet-processed columns. It pruned OPT-175B and BLOOM-176B to 50–60 % unstructured sparsity in a few hours with small perplexity increases (reported), supports 2:4 masks directly, and can quantize in the same pass.

<figure class="algo" data-fig="sparsegpt" data-intro="SparseGPT for one layer. Compare with GPTQ in Chapter 7: the only change is that some weights are set to zero (and the mask is chosen per block) instead of rounded.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">SparseGPT — one-shot pruning of one linear layer</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>W (d_out × d_in), calibration X, sparsity p (or N:M), block B = 128, damp λ</div>
<ol class="algo-lines">
<li data-s="1" data-note="Same Hessian and Cholesky factor as GPTQ — one per layer, shared by all rows.">H ← 2XXᵀ/n + λI ;  U ← chol(H⁻¹)ᵀ</li>
<li data-s="2" data-note="Process B columns at a time.">for each block of columns [i, i+B):</li>
<li class="i1" data-s="2" data-note="Adaptive mask selection: within each row of the block, prune the p fraction with the smallest OBS score w²/U_jj² — computed on weights that have already absorbed earlier errors. For 2:4, choose per group of 4 instead.">M ← lowest-p of W[:, block]² / diag(U)[block]² per row</li>
<li class="i1" data-s="2" data-note="Column by column inside the block.">for j in block:</li>
<li class="i2" data-s="3" data-note="Zero the pruned entries of column j (and optionally quantize the kept ones, like GPTQ).">q ← W[:, j] ⊙ (1 − M[:, j])</li>
<li class="i2" data-s="3" data-note="OBS update: push the error of zeroing onto the remaining columns of the block.">E[:, j] ← (W[:, j] − q) / U[j, j] ;  W[:, j+1:i+B] −= E[:, j] U[j, j+1:i+B]</li>
<li class="i1" data-s="5" data-note="Lazy update of everything after the block with one GEMM.">W[:, i+B:] −= E · U[block, i+B:]</li>
<li data-s="6" data-note="Sparse (and optionally quantized) layer; continue to the next layer with inputs from the pruned model.">return pruned W</li>
</ol>
<div class="algo-sig"><b>out</b>a p-sparse (or 2:4) layer whose output error is far below magnitude pruning</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

<details class="walk" id="walk-sparsegpt" data-walk="prune/sparsegpt"><summary>SparseGPT: prune a column and repair the rest</summary></details>

## Wanda: pruning by weights and activations

{% include spec.html id="wanda" %}

**Wanda** (Sun et al., 2023) noticed that most of SparseGPT’s gain over magnitude pruning comes from one effect: in LLMs a few input features have huge activations (Chapter 8), so a small weight on a loud input matters more than a large weight on a quiet one. Score each weight by

$$S_{ij} = |W_{ij}|\cdot\|X_j\|_2,$$

and prune the lowest scores **within each output row** (the comparison group matters as much as the score). No weight update, no Hessian, one forward pass — reported to match SparseGPT at 50 % on LLaMA models in a fraction of the time.

<figure class="algo" data-fig="wanda" data-intro="Wanda is three lines. The comparison group — per output row — is part of the method.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Wanda</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>W (d_out × d_in), calibration activations X (d_in × n), sparsity p</div>
<ol class="algo-lines">
<li data-s="0" data-note="Start from the weights alone: magnitude pruning would use |W|.">S ← |W|</li>
<li data-s="1" data-note="One forward pass: the ℓ2 norm of each input feature over all calibration tokens.">a_j ← ‖X[j, :]‖₂</li>
<li data-s="2" data-note="Activation-aware score: weight magnitude times the norm of the input it multiplies.">S ← |W| · a  <i>▷ broadcast over rows</i></li>
<li data-s="3" data-note="Prune the lowest-p scores within each output row (not globally, not per layer). For 2:4, pick within each group of 4.">for each row i: zero the p fraction of W[i, :] with smallest S[i, :]</li>
</ol>
<div class="algo-sig"><b>out</b>pruned W — no weights updated</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import numpy as np
rng = np.random.default_rng(1)
d_out, d_in, n = 256, 512, 2048
latent = rng.standard_normal((32, n)); X = rng.standard_normal((d_in, 32)) @ latent * 0.3 + 0.5 * rng.standard_normal((d_in, n))
X[rng.choice(d_in, 8, replace=False)] *= 12                                    # outlier input features
W = rng.standard_normal((d_out, d_in)) * 0.05
Y = W @ X; err = lambda Wp: np.linalg.norm(Y - Wp @ X) ** 2 / np.linalg.norm(Y) ** 2

def per_row(score, p):
    k = int(p * d_in); idx = np.argsort(score, axis=1)[:, :k]
    m = np.ones_like(W, bool); np.put_along_axis(m, idx, False, axis=1); return m
def magnitude(p): return W * per_row(np.abs(W), p)
def wanda(p):     return W * per_row(np.abs(W) * np.linalg.norm(X, axis=1)[None, :], p)

def sparsegpt(p, B=128, damp=0.01):
    Wc = W.copy(); H = 2 * X @ X.T / n; H += damp * np.mean(np.diag(H)) * np.eye(d_in)
    U = np.linalg.cholesky(np.linalg.inv(H)).T; Q = np.zeros_like(Wc)
    for i in range(0, d_in, B):
        blk = slice(i, i + B); score = Wc[:, blk] ** 2 / np.diag(U)[blk] ** 2
        k = int(p * B); prune = np.zeros_like(score, bool)
        np.put_along_axis(prune, np.argsort(score, axis=1)[:, :k], True, axis=1)     # adaptive per-block mask
        E = np.zeros((d_out, B))
        for j in range(i, i + B):
            q = np.where(prune[:, j - i], 0.0, Wc[:, j]); Q[:, j] = q
            E[:, j - i] = (Wc[:, j] - q) / U[j, j]
            Wc[:, j + 1:i + B] -= np.outer(E[:, j - i], U[j, j + 1:i + B])
        Wc[:, i + B:] -= E @ U[i:i + B, i + B:]
    return Q
for p in (0.5, 0.6, 0.7):
    print(f"{p:.0%} sparse: output error  magnitude {err(magnitude(p)):.4f} | Wanda {err(wanda(p)):.4f} | SparseGPT {err(sparsegpt(p)):.4f}")
```

```text
50% sparse: output error  magnitude 0.0747 | Wanda 0.0209 | SparseGPT 0.0035
60% sparse: output error  magnitude 0.1316 | Wanda 0.0388 | SparseGPT 0.0070
70% sparse: output error  magnitude 0.2150 | Wanda 0.0634 | SparseGPT 0.0144
```

Both activation-aware methods crush magnitude pruning on a layer with outlier input features, and SparseGPT’s compensating updates buy another large factor *on this layer*. Layer-local error overstates the end-to-end gap: on LLaMA-class models at 50 % unstructured sparsity the papers report similar perplexities for Wanda and SparseGPT; at higher sparsity and for 2:4 masks the weight updates matter more.

<div class="lab" data-lab="crit" id="lab-crit"><noscript>Interactive lab: Twelve weights and the size of their inputs: prune by magnitude or by Wanda and compare the damage.</noscript></div>

<details class="walk" id="walk-wanda" data-walk="prune/wanda"><summary>Wanda: size of the weight times size of its input</summary></details>

## Channel and filter pruning

{% include spec.html id="chanprune" %}

Removing whole output channels makes every tensor smaller and dense, so the speed-up is real on any hardware — but each removal costs more accuracy than removing scattered weights, so it is always followed by fine-tuning (and BN re-estimation, Chapter 6). Two classic criteria: the **L1 norm** of each filter (Li et al., 2016), and **network slimming** (Liu et al., 2017) — train with an L1 penalty on BatchNorm scale factors γ, then remove channels whose γ shrank toward zero; BN’s γ is a learned, per-channel gate that already exists. Pruning a channel also removes the matching input channel of every consumer, which in residual networks means pruning coupled channels together (dependency graphs, as in Torch-Pruning).

<details class="walk" id="walk-chanprune" data-walk="prune/chanprune"><summary>Channel pruning: remove whole filters and shrink both layers</summary></details>

### Which channels must go together: DepGraph

{% include spec.html id="depgraph" %}

Removing channel 3 from one convolution is easy. Removing it from a ResNet is not: a shortcut adds this tensor to another one, so the other layer must lose channel 3 as well, and so must every BatchNorm and every consumer. Writing these rules by hand for each architecture is where most structured-pruning projects fail. **DepGraph** (Fang et al., 2023) derives them. Every layer has an input side and an output side; connect sides that must stay equal, and each connected component is a group to prune as one unit.

{% include pfig.html id="depgraph" %}

```python
# A small dependency grouper: union-find over the (layer, side) dimensions of one residual stage
layers = {"stem": "conv", "bn0": "bn", "a.conv1": "conv", "a.bn1": "bn", "a.conv2": "conv", "a.bn2": "bn", "head": "linear"}
edges = [("stem", "bn0"), ("bn0", "a.conv1"), ("a.conv1", "a.bn1"), ("a.bn1", "a.conv2"), ("a.conv2", "a.bn2"), ("a.bn2", "head"), ("bn0", "head")]
adds = [("bn0", "a.bn2")]                                                   # shortcut: these two outputs are summed
parent = {}
def find(x): parent.setdefault(x, x); return x if parent[x] == x else find(parent[x])
def union(a, b): parent[find(a)] = find(b)
for name, kind in layers.items():
    if kind == "bn": union((name, "in"), (name, "out"))                       # BatchNorm keeps channels one-to-one
for a, b in edges: union((a, "out"), (b, "in"))
for a, b in adds: union((a, "out"), (b, "out"))
groups = {}
for name in layers:
    for side in ("in", "out"): groups.setdefault(find((name, side)), []).append(f"{name}.{side}")
for g in groups.values():
    if len(g) > 1: print(len(g), "coupled:", ", ".join(g))
```

```text
8 coupled: stem.out, bn0.in, bn0.out, a.conv1.in, a.conv2.out, a.bn2.in, a.bn2.out, head.in
4 coupled: a.conv1.out, a.bn1.in, a.bn1.out, a.conv2.in
```

Score a group by summing the importance of all its members, not of one layer: a channel that looks small in `a.conv1` may be large everywhere else. The authors’ library, [Torch-Pruning](https://github.com/VainF/Torch-Pruning), traces the graph for you and covers ResNets, YOLO, ViTs and LLMs:

```python
# no-run: structured pruning of a CNN with Torch-Pruning
import torch, torch_pruning as tp
imp = tp.importance.GroupMagnitudeImportance(p=2)
pruner = tp.pruner.BasePruner(model, torch.randn(1, 3, 224, 224), importance=imp, pruning_ratio=0.3,
                              ignored_layers=[model.fc], round_to=16)          # multiples of 16 suit SIMD lanes and NPU arrays
pruner.step()                                                                   # then fine-tune with distillation
```

<details class="walk" id="walk-depgraph" data-walk="prune/depgraph"><summary>DepGraph: which channels have to go together</summary></details>

### How much to remove from each layer: AMC and NetAdapt

{% include spec.html id="amc" %}

A uniform 30 % is never the best plan. Early layers are sensitive and expensive, late ones are redundant and cheap. **AMC** (He et al., 2018) lets a reinforcement-learning agent propose each layer’s ratio and rewards it for accuracy under a latency limit. **NetAdapt** (Yang et al., 2018) is a greedy loop that is easier to reproduce: try shrinking each layer until the *measured* latency falls by a fixed step, keep the option that loses the least accuracy, and repeat. Whichever you use, take latency from a lookup table measured on the device and never from FLOPs.

<details class="walk" id="walk-amc" data-walk="prune/amc"><summary>AMC and NetAdapt: how much to remove from each layer</summary></details>

## Structured pruning of LLMs

{% include spec.html id="llmstruct" %}

For LLMs, structured pruning removes whole **layers (depth)**, or **attention heads, MLP neurons and embedding channels (width)**:

- **Depth.** ShortGPT (Men et al., 2024) scores each layer by its **Block Influence**, $\mathrm{BI}(\ell) = 1 - \mathbb{E}\big[\cos(h_{\ell-1}, h_\ell)\big]$ — how much the layer changes the residual stream — and finds that a quarter of the layers of many LLMs can be removed with modest loss. Depth pruning gives the larger latency gain, since layers run sequentially.
- **Width.** SliceGPT (Ashkboos et al., 2024) rotates the residual stream with PCA (computational invariance, Chapter 8) and deletes the least important principal directions, shrinking every weight matrix. LLM-Pruner (Ma et al., 2023) removes coupled structures by gradient-based importance and recovers with LoRA.
- **Minitron** (Muralidharan et al., 2024; NVIDIA): rank heads, neurons and embedding channels by **activation-based importance** on a small calibration set, prune, then **distil** from the original model (Chapter 11). With retraining, **width pruning beats depth pruning** at equal size; depth-pruned models are faster. The reported recipe used under 3 % of the original training tokens to produce 8 B and 4 B models from 15 B and 8 B parents.

```python
import numpy as np
rng = np.random.default_rng(2)
L, T, d = 16, 512, 256
h = rng.standard_normal((T, d)); hs = [h]
contrib = np.r_[np.full(4, 0.9), rng.uniform(0.05, 0.6, L - 6), np.full(2, 0.9)]   # middle layers change the stream less
for l in range(L):
    h = h + contrib[l] * rng.standard_normal((T, d)); hs.append(h)
cos = lambda a, b: np.mean(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))
bi = np.array([1 - cos(hs[l], hs[l + 1]) for l in range(L)])
order = np.argsort(bi)
print("block influence per layer:", np.round(bi, 3))
print("ShortGPT would drop first:", sorted(order[:4].tolist()), "(lowest influence)")
```

```text
block influence per layer: [0.257 0.169 0.126 0.101 0.006 0.034 0.011 0.025 0.01  0.009 0.022 0.008
 0.004 0.03  0.063 0.056]
ShortGPT would drop first: [4, 9, 11, 12] (lowest influence)
```

{% include recipe.html id="llm-smaller" %}

<details class="walk" id="walk-llmstruct" data-walk="prune/llmstruct"><summary>Structured pruning of a language model: neurons out, then distil</summary></details>

## MoE expert pruning: REAP

{% include spec.html id="expertprune" %}

Mixture-of-experts models hold most of their parameters in experts that each token barely uses — and some experts are used, and matter, far less than others. Removing whole experts is the cleanest structured pruning there is: the remaining experts are unchanged dense layers, so any quantization format still applies. **REAP** (Cerebras Research, 2025) scores each expert by **router-weighted expert activation**: over the calibration tokens routed to it, the average of the gate value times the norm of the expert’s output — capturing both how often an expert is used and how much it contributes when it is. REAP argued that for one-shot compression of generative models **pruning beats merging** experts, reporting near-lossless results with 50 % of experts removed from Qwen3-Coder-480B and Kimi-K2 on code benchmarks; merging methods (HC-SMoE, REAM) and hybrids (PRIME, 2026) are the active counterpoint.

```python
import numpy as np
rng = np.random.default_rng(3)
E, k, T, d = 16, 2, 8192, 64
router_logits = rng.standard_normal((T, E)) + np.linspace(1.0, -1.0, E)        # some experts are chosen more often
gates = np.exp(router_logits); gates /= gates.sum(1, keepdims=True)
topk = np.argsort(-gates, 1)[:, :k]
out_scale = rng.uniform(0.2, 2.0, E)                                            # some experts contribute more
freq, reap = np.zeros(E), np.zeros(E)
for e in range(E):
    routed = (topk == e).any(1); freq[e] = routed.mean()
    norms = out_scale[e] * np.linalg.norm(rng.standard_normal((routed.sum(), d)), axis=1)
    reap[e] = np.mean(gates[routed, e] * norms) if routed.any() else 0
print("prune by frequency:", sorted(np.argsort(freq)[:8].tolist()))
print("prune by REAP      :", sorted(np.argsort(reap)[:8].tolist()))
print("experts kept by REAP that frequency would prune:", sorted(int(e) for e in set(np.argsort(freq)[:8]) - set(np.argsort(reap)[:8])))
```

```text
prune by frequency: [8, 9, 10, 11, 12, 13, 14, 15]
prune by REAP      : [1, 5, 6, 9, 10, 12, 14, 15]
experts kept by REAP that frequency would prune: [8, 11, 13]
```

{% include recipe.html id="moe-memory" %}

<details class="walk" id="walk-expertprune" data-walk="prune/expertprune"><summary>REAP: remove the experts that are rarely needed</summary></details>

## One-shot vs iterative

| | One-shot (SparseGPT, Wanda, REAP, Minitron-prune) | Iterative (GMP, IMP, movement) |
|---|---|---|
| Training | none, or short recovery | interleaved with training |
| Scale | any (hours for 100 B+) | small–medium models |
| Accuracy at 50 % unstructured | close to dense for LLMs | close to dense |
| Accuracy at 80–90 % | poor without recovery | good |
| Structured pruning | needs distillation afterwards | built in |

Whichever you choose, **recover with distillation** (Chapter 11), **prune before you quantize** (stage 5 before stage 6), and evaluate on tasks that stress what pruning removes first — long-context retrieval and knowledge-heavy QA degrade earlier than perplexity suggests.

<div class="callout ponder"><span class="ct">Open question</span>
<p>Width pruning plus distillation reaches a given size more cheaply than training that size from scratch. Is that because the large model’s training found better features than the small model could, or because distillation is a better training signal than the data? Minitron’s results are consistent with both.</p>
</div>

## Crossing over: SparseGPT and Wanda on CNNs

Like GPTQ, these two methods need only a weight matrix and its inputs, so the unfolding of [Chapter 7](07_llm_weight_only.md#gptq-on-convolutions) brings them to convolutions. We pruned two CNNs in one shot, without any retraining:

{% include xres.html rows="s50-magnitude,s50-wanda,s50-sparsegpt,s70-magnitude,s70-wanda,s70-sparsegpt" cap="One-shot unstructured pruning of CNNs" %}

- **SparseGPT is the one to bring.** At 50 % sparsity ResNet-18 kept {{ site.data.crossover.resnet18.rows["s50-sparsegpt"].top1 }} % top-1, from {{ site.data.crossover.resnet18.rows["fp32"].top1 }} % dense. Wanda kept {{ site.data.crossover.resnet18.rows["s50-wanda"].top1 }} % and magnitude {{ site.data.crossover.resnet18.rows["s50-magnitude"].top1 }} %. At 70 % SparseGPT holds {{ site.data.crossover.resnet18.rows["s70-sparsegpt"].top1 }} % and the other two collapse, because only SparseGPT adjusts the surviving weights.
- **Wanda beat magnitude at 50 %, but perhaps not for the reason it does on LLMs.** BatchNorm leaves few loud channels to protect. Wanda also compares weights within one row, while our magnitude baseline uses one threshold per layer; we did not separate the two effects.
- **Depthwise networks do not survive.** MobileNetV2 falls to {{ site.data.crossover.mobilenetv2.rows["s50-sparsegpt"].top1 }} % with SparseGPT at 50 % and to zero with the other two.
- **BatchNorm re-estimation rescues broken networks and hurts healthy ones here.** It lifted 70 % magnitude pruning on ResNet-18 from {{ site.data.crossover.resnet18.rows["s70-magnitude"].top1 }} % to {{ site.data.crossover.resnet18.rows["s70-magnitude-bn"].top1 }} %, but lowered 50 % SparseGPT from {{ site.data.crossover.resnet18.rows["s50-sparsegpt"].top1 }} % to {{ site.data.crossover.resnet18.rows["s50-sparsegpt-bn"].top1 }} %. Our calibration images cover only ten classes; see the pitfall in [Chapter 6](06_classic_ptq.md). ResNet-50 shows the good case: 70 % SparseGPT alone gave {{ site.data.crossover.resnet50.rows["s70-sparsegpt"].top1 }} %, and {{ site.data.crossover.resnet50.rows["s70-sparsegpt-bn"].top1 }} % after re-estimation.
- **The runtime question stays the same.** Unstructured zeros do not speed up a CNN on a GPU or NPU. Use the 2:4 variant for TensorRT, or CPU runtimes with sparse kernels such as XNNPACK.
- **CNNs can afford retraining.** One-shot methods exist because nobody can retrain a 175 B model. For a CNN with a day of GPU time, gradual magnitude pruning with distillation still wins. Use one-shot pruning when you have no training pipeline, or as the starting point of a short fine-tune.

**The direction back** is structured pruning. Channel pruning with importance scores, dependency groups and distillation was routine for CNNs by 2019. LLM-Pruner and Minitron apply the same three steps to heads, neurons and embedding width. The residual stream is one long shortcut, which is why pruning the embedding width touches every layer.

## Key Takeaways

- A pruning method = a score + a schedule + a recovery.
- Magnitude with gradual schedules is a strong baseline; OBS adds curvature and compensating updates — the basis of SparseGPT and GPTQ.
- Movement pruning suits fine-tuning; lottery tickets explain why sparse networks can train.
- For LLMs, activation-aware scores matter: Wanda ($\vert W\vert\cdot\Vert X\Vert$ per row) is nearly as good as SparseGPT at a fraction of the cost.
- Structured pruning (channels, heads, layers, experts) gives speed everywhere but needs distillation; Minitron finds width beats depth after retraining.
- MoE experts are pruned by router-weighted contribution (REAP), not by frequency alone.
- Structural pruning acts on dependency groups. DepGraph finds them automatically for CNNs, ViTs and LLMs.
- Choose per-layer ratios from measured latency (AMC, NetAdapt), not from FLOPs.
- SparseGPT and Wanda run on CNNs through unfolding, and SparseGPT clearly did better in our runs, but a CNN that can be fine-tuned should be.

## Check Yourself

<details class="check"><summary>What does OBS add over OBD, and why does it matter?</summary>
<p>OBD uses a diagonal Hessian and does not change the remaining weights. OBS uses the full (inverse) Hessian both to score each weight and to update the survivors to compensate ($\delta w = -\frac{w_q}{[H^{-1}]_{qq}}\,H^{-1}e_q$), which can remove far more weights for the same loss increase when inputs are correlated.</p></details>
<details class="check"><summary>Why does Wanda compare scores within each output row instead of across the whole layer?</summary>
<p>Rows (output neurons) have different overall scales; a global threshold would prune whole rows that happen to have small weights while keeping many redundant weights in large rows. Per-row comparison keeps every output’s contribution balanced, which the paper found important for LLMs.</p></details>
<details class="check"><summary>A GMP run goes from 0 to 80 % sparsity in 10 steps. What sparsity after step 5?</summary>
<p>s = 0.8 + (0 − 0.8)(1 − 0.5)³ = 0.8 − 0.1 = 70 %. The cubic schedule front-loads pruning.</p></details>
<details class="check"><summary>Why can a depth-pruned model be faster than a width-pruned model with the same parameter count?</summary>
<p>Layers execute sequentially, so removing layers removes whole steps of latency; width pruning keeps the same number of sequential steps, each slightly cheaper, and narrower matmuls use the hardware less efficiently.</p></details>
<details class="check"><summary>Why might pruning experts be friendlier than merging them for a block-quantized deployment?</summary>
<p>Pruning leaves the surviving experts’ weights unchanged, so their existing (block-scaled) quantization still applies. Merging creates new weights (averages of several experts) that must be re-quantized, and averaging distinct experts can blur specialised behaviour.</p></details>
<details class="check"><summary>In a residual stage, why can the middle convolution be pruned independently but the last one not?</summary>
<p>The output of the middle convolution feeds only its own BatchNorm and the next convolution, so its group is local. The last convolution’s output is added to the shortcut, which ties its channels to the stem, to every other block in the stage and to all their consumers.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Optimal Brain Damage | LeCun, Denker & Solla, NeurIPS 1989 | [proceedings](https://proceedings.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html) | Diagonal Hessian saliency |
| Second order derivatives for network pruning: Optimal Brain Surgeon | Hassibi & Stork, NeurIPS 1992 | [proceedings](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html) | OBS update |
| Learning both Weights and Connections | Han et al., NeurIPS 2015 | [arXiv:1506.02626](https://arxiv.org/abs/1506.02626) | Magnitude pruning + retraining |
| To prune, or not to prune | Zhu & Gupta, 2017 | [arXiv:1710.01878](https://arxiv.org/abs/1710.01878) | GMP schedule; large-sparse vs small-dense |
| The Optimal BERT Surgeon | Kurtic et al., EMNLP 2022 | [arXiv:2203.07259](https://arxiv.org/abs/2203.07259) | Scalable second-order pruning |
| Movement Pruning | Sanh, Wolf & Rush, NeurIPS 2020 | [arXiv:2005.07683](https://arxiv.org/abs/2005.07683) | Movement scores |
| The Lottery Ticket Hypothesis | Frankle & Carbin, ICLR 2019 | [arXiv:1803.03635](https://arxiv.org/abs/1803.03635) | Winning tickets |
| Stabilizing the Lottery Ticket Hypothesis | Frankle et al., 2019 | [arXiv:1903.01611](https://arxiv.org/abs/1903.01611) | Rewinding |
| SparseGPT | Frantar & Alistarh, ICML 2023 | [arXiv:2301.00774](https://arxiv.org/abs/2301.00774) | One-shot OBS for LLMs |
| Wanda | Sun et al., ICLR 2024 | [arXiv:2306.11695](https://arxiv.org/abs/2306.11695) | Activation-aware pruning |
| Pruning Filters for Efficient ConvNets | Li et al., ICLR 2017 | [arXiv:1608.08710](https://arxiv.org/abs/1608.08710) | L1 filter pruning |
| Network Slimming | Liu et al., ICCV 2017 | [arXiv:1708.06519](https://arxiv.org/abs/1708.06519) | BN-γ channel pruning |
| LLM-Pruner | Ma et al., NeurIPS 2023 | [arXiv:2305.11627](https://arxiv.org/abs/2305.11627) | Dependency-aware structured pruning |
| SliceGPT | Ashkboos et al., ICLR 2024 | [arXiv:2401.15024](https://arxiv.org/abs/2401.15024) | PCA-based width pruning |
| ShortGPT | Men et al., 2024 | [arXiv:2403.03853](https://arxiv.org/abs/2403.03853) | Block influence, layer removal |
| Compact Language Models via Pruning and Knowledge Distillation (Minitron) | Muralidharan et al., 2024 | [arXiv:2407.14679](https://arxiv.org/abs/2407.14679) | Prune + distil recipe |
| LLM Pruning and Distillation in Practice: The Minitron Approach | Sreenivas et al., 2024 | [arXiv:2408.11796](https://arxiv.org/abs/2408.11796) | Width vs depth on Llama 3.1 / Mistral NeMo |
| REAP the Experts | Cerebras Research, ICLR 2026 | [arXiv:2510.13999](https://arxiv.org/abs/2510.13999) | Router-weighted expert pruning |
| PRIME: Frequency-Aware Unified Pruning and Merging for MoE | 2026 | [arXiv:2610.13982](https://arxiv.org/abs/2610.13982) | Pruning vs merging |
| DepGraph: Towards Any Structural Pruning | Fang et al., CVPR 2023 | [arXiv:2301.12900](https://arxiv.org/abs/2301.12900) | Dependency groups; Torch-Pruning |
| AMC: AutoML for Model Compression | He et al., ECCV 2018 | [arXiv:1802.03494](https://arxiv.org/abs/1802.03494) | Learned per-layer ratios |
| NetAdapt | Yang et al., ECCV 2018 | [arXiv:1804.03230](https://arxiv.org/abs/1804.03230) | Greedy latency-driven pruning |

---

**Next:** [Chapter 15 — Low-Rank, Clustering & Palettization](15_low_rank_and_sharing.md) — removing redundancy not by zeroing weights but by sharing them: factorisations, codebooks and entropy coding.

[← Back to Contents](./README.md)
