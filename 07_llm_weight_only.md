---
title: "LLM Weight-Only PTQ"
description: "Quantizing billion-parameter transformers' weights to 4, 3 and 2 bits with calibration data: the layer-wise Hessian objective, GPTQ (implemented), AWQ, HQQ, SpQR/SqueezeLLM, incoherence and vector quantization (QuIP#, QTIP, AQLM), GGUF k-quants and imatrix, AutoRound and EXL2/EXL3."
techniques: [gptq, awq, hqq, spqr, quip, aqlm, gguf, autoround, exl, gptaq]
related:
  - { id: langmod-qtech, why: "Producing GPTQ/AWQ/GGUF checkpoints for real models in 2026." }
  - { id: langmod-qbench, why: "Benchmarks across formats and a decision guide." }
  - { id: huggingface, why: "Loading quantized checkpoints in the Hugging Face stack." }
---

[← Back to Contents](./README.md)

# LLM Weight-Only PTQ

> **The one-sentence version:** At batch 1 an LLM is bound by reading its weights, so storing them in 4 bits makes decode up to 3–4× faster — and the methods that make 4 bits (and then 3 and 2) nearly lossless all quantize with a calibration set, choosing roundings or scales that minimise each layer’s output error rather than each weight’s.

Weight-only quantization keeps activations in BF16 and dequantizes weights inside the matmul kernel (W4A16). It does not reduce FLOPs, so it barely helps prefill or large-batch serving; it is the right tool for **memory-bound decode** and for **fitting** a model at all (Chapter 1). This chapter is the core of local and edge LLM inference.

## The layer-wise objective

For a linear layer with weight $W \in \mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$ and calibration inputs $X \in \mathbb{R}^{d_{\text{in}}\times n}$, every method in this chapter (and the classic ones in Chapter 6) approximately solves

$$\min_{\hat W \in \mathcal{Q}} \ \big\|WX - \hat WX\big\|_F^2 \;=\; \sum_{\text{rows } r} (w_r - \hat w_r)^\top H\, (w_r - \hat w_r), \qquad H = XX^\top.$$

The **Hessian** $H$ (up to a factor 2) couples the input dimensions: an error in weight $j$ can be cancelled by adjusting weight $k$ in the same row if inputs $j$ and $k$ are correlated. Round-to-nearest ignores $H$ entirely. GPTQ exploits it with optimal-brain-surgeon updates; AWQ uses only its diagonal to decide which channels to protect; vector quantizers exploit it by quantizing several weights jointly.

## GPTQ

{% include spec.html id="gptq" %}

GPTQ (Frantar et al., 2022) descends from **Optimal Brain Surgeon** (Chapter 14): quantizing weight $q$ and then optimally updating the remaining weights to compensate costs

$$\delta_{\text{rest}} = -\frac{w_q - \operatorname{quant}(w_q)}{[H^{-1}]_{qq}}\,(H^{-1})_{:,q}.$$

Doing that weight by weight in a greedy order (OBQ) is $O(d^3)$ per row and impossibly slow for LLMs. GPTQ’s three insights made it practical: quantize **columns in a fixed order** for all rows at once (so $H^{-1}$ is shared by every row); use the **Cholesky factor** of $H^{-1}$, which contains exactly the row-wise updates needed, computed once and numerically stable; and apply updates **lazily in blocks** of 128 columns so the work is a GEMM rather than a rank-1 update per column.

<figure class="algo" data-fig="gptq" data-intro="GPTQ for one linear layer. Rows are output channels, columns are input channels; every row is processed in parallel. Step through and watch the error flow rightwards.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">GPTQ — quantize one linear layer</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>W (d_out × d_in), calibration X (d_in × n), bits b, group g = 128, block B = 128, damp λ = 0.01</div>
<ol class="algo-lines">
<li data-s="0" data-note="Optional ‘act-order’: process the input columns with the largest diag(H) (the loudest inputs) first, while there is the most freedom left to compensate their error.">perm ← argsort(diag(H), descending) <i>▷ act-order (optional)</i></li>
<li data-s="1" data-note="The layer Hessian. Dampening by 1 % of the mean diagonal keeps it invertible when some inputs are always zero or perfectly correlated.">H ← 2 X Xᵀ / n + λ · mean(diag H) · I <span class="sh">d_in × d_in</span></li>
<li data-s="1" data-note="Upper Cholesky factor of the inverse Hessian. Row j of U holds exactly the coefficients for propagating column j’s error to columns j+1…">U ← chol(H⁻¹)ᵀ <span class="sh">upper</span></li>
<li data-s="2" data-note="Blocks of B columns: errors are applied immediately inside the block and lazily (one GEMM) to the columns after it.">for each block of columns [i, i+B):</li>
<li class="i1" data-s="2" data-note="Columns one by one inside the block, all rows in parallel.">for j in block:</li>
<li class="i2" data-s="2" data-note="Group-wise scale: computed from the (already error-updated) weights the first time column j starts a new group of g columns.">if j mod g = 0: s ← scale(W[:, j : j+g])</li>
<li class="i2" data-s="2" data-note="Quantize column j with the current scale — round to nearest, but on weights that already absorbed upstream errors.">Q[:, j] ← quant(W[:, j], s)</li>
<li class="i2" data-s="3" data-note="Scaled error of this column.">E[:, j] ← (W[:, j] − Q[:, j]) / U[j, j]</li>
<li class="i2" data-s="3" data-note="Propagate to the rest of the block immediately: W[:, k] −= E[:, j] · U[j, k] for k in (j, block end).">W[:, j+1 : i+B] −= E[:, j] · U[j, j+1 : i+B]</li>
<li class="i1" data-s="5" data-note="Lazy batch update: one matrix multiply applies the whole block’s errors to every remaining column. This is what makes GPTQ fast on GPUs.">W[:, i+B :] −= E[:, block] · U[block, i+B :]</li>
<li data-s="6" data-note="Undo the act-order permutation; store integer codes, per-group scales (and zeros), and the permutation (g_idx) if act-order was used.">return Q (and g_idx if permuted)</li>
</ol>
<div class="algo-sig"><b>out</b>quantized W, per-group scales; the output error ‖WX − QX‖² is far below round-to-nearest</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

A complete implementation fits in a screen of NumPy:

```python
import numpy as np
rng = np.random.default_rng(0)
d_out, d_in, n, bits, g = 256, 512, 2048, 4, 128

# a layer whose inputs are correlated and have a few loud channels — like real LLM activations
latent = rng.standard_normal((48, n)); mixing = rng.standard_normal((d_in, 48)) * 0.4
X = mixing @ latent + 0.3 * rng.standard_normal((d_in, n)); X[rng.choice(d_in, 8, replace=False)] *= 6
W = rng.standard_normal((d_out, d_in)) * 0.02

def quant(w, s, z, qmax):                              # asymmetric INT-b, per-row scale/zero for this group
    return (np.clip(np.round(w / s) + z, 0, qmax) - z) * s

def grid(wg, qmax):                                    # min-max asymmetric params per row for a group
    lo, hi = np.minimum(wg.min(1), 0), np.maximum(wg.max(1), 0)
    s = np.maximum(hi - lo, 1e-8) / qmax; return s[:, None], np.round(-lo / s)[:, None]

def rtn(W):
    qmax, Q = 2 ** bits - 1, np.empty_like(W)
    for i in range(0, d_in, g):
        s, z = grid(W[:, i:i + g], qmax); Q[:, i:i + g] = quant(W[:, i:i + g], s, z, qmax)
    return Q

def gptq(W, X, blocksize=128, damp=0.01, act_order=True):
    W = W.copy(); qmax = 2 ** bits - 1
    H = 2 * X @ X.T / X.shape[1]
    perm = np.argsort(-np.diag(H)) if act_order else np.arange(d_in)
    W, H = W[:, perm], H[perm][:, perm]
    H += damp * np.mean(np.diag(H)) * np.eye(d_in)
    U = np.linalg.cholesky(np.linalg.inv(H)).T                   # upper Cholesky of H^-1
    Q = np.zeros_like(W)
    for i in range(0, d_in, blocksize):
        E = np.zeros((d_out, blocksize))
        for j in range(i, i + blocksize):
            if (j - i) % g == 0: s, z = grid(W[:, j:j + g], qmax)   # scales from error-updated weights
            Q[:, j] = quant(W[:, j:j + 1], s, z, qmax)[:, 0]
            E[:, j - i] = (W[:, j] - Q[:, j]) / U[j, j]
            W[:, j + 1:i + blocksize] -= np.outer(E[:, j - i], U[j, j + 1:i + blocksize])
        W[:, i + blocksize:] -= E @ U[i:i + blocksize, i + blocksize:]   # lazy batch update
    return Q[:, np.argsort(perm)]

rel = lambda Q: np.linalg.norm((W - Q) @ X) ** 2 / np.linalg.norm(W @ X) ** 2
print(f"INT{bits} g{g}: RTN output error {rel(rtn(W)):.3e}")
print(f"INT{bits} g{g}: GPTQ             {rel(gptq(W, X, act_order=False)):.3e}")
print(f"INT{bits} g{g}: GPTQ + act-order {rel(gptq(W, X, act_order=True)):.3e}")
```

```text
INT4 g128: RTN output error 9.973e-03
INT4 g128: GPTQ             4.538e-04
INT4 g128: GPTQ + act-order 3.602e-04
```

<div class="lab" data-lab="gptq" id="lab-gptq"><noscript>Interactive lab: output error of round-to-nearest vs GPTQ on a 16×64 layer as columns are processed, for 2–8 bits and three dampening values.</noscript></div>

<div class="callout practice"><span class="ct">In practice</span>
<p>Defaults that work: 128–512 calibration sequences of 2048 tokens from a general corpus (C4, FineWeb) or the target domain; group size 128; symmetric or asymmetric (asymmetric is slightly better at 4 bits); dampening 0.01, raised to 0.1 if the Cholesky fails; act-order on with <em>static groups</em> so kernels need no per-column index gather. Quantize layers sequentially and feed each layer the inputs produced by the already-quantized layers before it. A 70 B model takes a few GPU-hours.</p>
</div>

<details class="walk" id="walk-gptq" data-walk="llmq/gptq"><summary>GPTQ: round one column, let the others absorb the error</summary></details>

### GPTAQ: aim at the original output

{% include spec.html id="gptaq" %}

GPTQ minimises $\Vert(W-\hat W)X\Vert^2$ with the *same* inputs on both sides. In a real network the earlier layers are already quantized, so layer $\ell$ receives $\hat X$, not $X$. You can feed $\hat X$ to GPTQ, but then it copies the behaviour of the original weights on wrong inputs. **GPTAQ** (Li et al., 2025) asks for what you really want: the original output, produced from the inputs the layer will actually see.

$$\min_{\hat W}\ \| W X - \hat W \hat X \|_F^2 .$$

Expand the square and you get ordinary GPTQ with $H = 2\hat X \hat X^\top$, started from *shifted* weights: the least-squares solution $W^\star = W X\hat X^\top(\hat X\hat X^\top)^{-1}$. The rest of the algorithm is unchanged.

```python
import numpy as np
rng = np.random.default_rng(3)
d_out, d_in, n, bits = 64, 96, 4096, 3
X = rng.standard_normal((d_in, 24)) @ rng.standard_normal((24, n)) * .3 + .4 * rng.standard_normal((d_in, n))
Xq = X * (1 + .15 * rng.standard_normal((d_in, 1))) + .15 * rng.standard_normal(X.shape)   # what earlier quantized layers deliver: gain errors + noise
W = rng.standard_normal((d_out, d_in)) * .05

def gptq(W0, Xc):                                                  # per-row scale, fixed order
    W = W0.copy(); s = np.abs(W).max(1) / (2 ** (bits - 1) - 1); H = 2 * Xc @ Xc.T / n; H += .01 * np.diag(H).mean() * np.eye(d_in)
    U = np.linalg.cholesky(np.linalg.inv(H)).T; Q = np.zeros_like(W)
    for j in range(d_in):
        Q[:, j] = np.clip(np.round(W[:, j] / s), -2 ** (bits - 1), 2 ** (bits - 1) - 1) * s
        W[:, j + 1:] -= np.outer((W[:, j] - Q[:, j]) / U[j, j], U[j, j + 1:])
    return Q
Hq = Xq @ Xq.T; Wstar = W @ X @ Xq.T @ np.linalg.inv(Hq + .01 * np.diag(Hq).mean() * np.eye(d_in))
err = lambda Q: np.linalg.norm(W @ X - Q @ Xq) ** 2 / np.linalg.norm(W @ X) ** 2
print(f"error against the ORIGINAL output, W{bits}")
print(f"  no weight quantization at all  {err(W):.4f}")
print(f"  GPTQ calibrated on X           {err(gptq(W, X)):.4f}")
print(f"  GPTQ calibrated on X-hat       {err(gptq(W, Xq)):.4f}")
print(f"  GPTAQ                          {err(gptq(Wstar, Xq)):.4f}")
```

```text
error against the ORIGINAL output, W3
  no weight quantization at all  0.0342
  GPTQ calibrated on X           0.0561
  GPTQ calibrated on X-hat       0.0553
  GPTAQ                          0.0249
```

The gain is largest when activations are quantized too, or when weights go below 4 bits. The authors report DeiT-S at W2A4 rising from 38.4 % to 46.8 % top-1. If you have used AdaRound on CNNs this will look familiar: good implementations always fed quantized inputs and matched full-precision outputs.

<details class="walk" id="walk-gptaq" data-walk="llmq/gptaq"><summary>GPTAQ: aim at the output of the original model</summary></details>

## AWQ: protect the salient channels

{% include spec.html id="awq" %}

AWQ (Lin et al., 2023) starts from an observation: about 1 % of a layer’s weights matter far more than the rest, and they are the ones multiplied by **large activations** (the outlier channels of Chapter 4). Keeping them in FP16 would work but breaks the kernel. Instead, scale them: multiply input channel $j$ of $W$ by $s_j > 1$ and divide the activation by $s_j$ (folded into the preceding LayerNorm or linear layer). The function is unchanged, but the salient weights now occupy more quantization levels, so their *relative* rounding error shrinks. The scale is $s_j = \overline{\vert x_j\vert}^{\,\alpha}$, with $\alpha \in [0, 1]$ chosen by grid search on the layer’s output error.

{% include pfig.html id="awq" %}

<figure class="algo" data-fig="awq" data-intro="AWQ’s search for one linear layer (in practice, for all layers that share an input, e.g. q/k/v projections).">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">AWQ — activation-aware scale search</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>W (d_out × d_in), calibration X, group g = 128, grid of α ∈ {0, 0.05, …, 1}</div>
<ol class="algo-lines">
<li data-s="1" data-note="Saliency is measured on activations, not weights: the mean magnitude of each input channel over calibration tokens.">a_j ← mean_t |X[j, t]|</li>
<li data-s="2" data-note="Try a family of scales interpolating between ‘no scaling’ (α = 0) and ‘fully proportional to activation’ (α = 1).">for α in grid:</li>
<li class="i1" data-s="2" data-note="Normalise so the scales do not change the overall magnitude of W.">s ← a^α / √(max(a^α) · min(a^α))</li>
<li class="i1" data-s="3" data-note="Quantize the scaled weight with ordinary group-wise RTN, then undo the scale on the activation side — the error is measured on the real output.">ŷ ← Q(W · diag(s)) · (diag(s)⁻¹ X)</li>
<li class="i1" data-s="3" data-note="Score this α.">err[α] ← ‖WX − ŷ‖²</li>
<li data-s="3" data-note="Keep the best α; fold 1/s into the previous op (LayerNorm weight or the preceding linear layer) so inference cost is unchanged.">α* ← argmin err ;  fold diag(s*)⁻¹ into the producer of X</li>
<li data-s="3" data-note="AWQ also searches a weight clipping ratio per group afterwards (another small grid search).">optional: grid-search per-group clipping</li>
</ol>
<div class="algo-sig"><b>out</b>scaled, group-quantized W; fused inverse scales</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import numpy as np
rng = np.random.default_rng(1)
d_out, d_in, n, g = 256, 512, 1024, 128
X = rng.standard_normal((d_in, n)); X[rng.choice(d_in, 6, replace=False)] *= 20     # salient input channels
W = rng.standard_normal((d_out, d_in)) * 0.02

def q4_groups(W):
    Wg = W.reshape(d_out, -1, g); lo, hi = Wg.min(2, keepdims=True), Wg.max(2, keepdims=True)
    s = (hi - lo) / 15; z = np.round(-lo / s)
    return ((np.clip(np.round(Wg / s) + z, 0, 15) - z) * s).reshape(W.shape)

Y = W @ X; err = lambda Yq: np.linalg.norm(Y - Yq) ** 2 / np.linalg.norm(Y) ** 2
a = np.abs(X).mean(1)
results = []
for alpha in np.linspace(0, 1, 21):
    s = a ** alpha; s /= np.sqrt(s.max() * s.min())
    results.append((err(q4_groups(W * s) @ (X / s[:, None])), alpha))
best_err, best_alpha = min(results)
print(f"RTN INT4 g128           : {err(q4_groups(W) @ X):.3e}")
print(f"AWQ (alpha* = {best_alpha:.2f})       : {best_err:.3e}")
```

```text
RTN INT4 g128           : 9.159e-03
AWQ (alpha* = 0.35)       : 3.788e-03
```

AWQ needs only a forward pass and a small grid search per layer, is robust to the choice of calibration data (it fits one scalar per layer, not one rounding per weight), and its scaled weights are ordinary INT4 groups, so it runs on every W4A16 kernel. GPTQ and AWQ are close in accuracy at 4 bits; GPTQ usually wins at 3 bits; their combination (AWQ scaling, then GPTQ rounding) is common in production toolkits but buys little over either alone.

<details class="walk" id="walk-awq" data-walk="llmq/awq"><summary>AWQ: scale up the columns that see large activations</summary></details>

## HQQ: no calibration data

{% include spec.html id="hqq" %}

Half-Quadratic Quantization (Badri & Shaji, 2023) asks for the zero-point and scale that minimise a **sparsity-promoting** $\ell_p$ ($p < 1$) norm of the weight error — robust to the few large errors that dominate an $\ell_2$ fit — and solves it with half-quadratic splitting: alternate a closed-form shrinkage step on an auxiliary error variable with a closed-form update of the zero-point. No calibration data, no gradients, seconds per layer.

```python
import numpy as np
rng = np.random.default_rng(2)
W = rng.standard_t(df=4, size=(4096, 64)) * 0.02              # one 64-weight group per row
qmax = 15                                                        # INT4 asymmetric

def init(W):
    lo, hi = W.min(1, keepdims=True), W.max(1, keepdims=True)
    s = (hi - lo) / qmax; return s, np.round(-lo / s)
deq = lambda Q, s, z: (Q - z) * s

def hqq(W, p=0.7, beta=10.0, kappa=1.01, iters=20):
    s, z = init(W); z = z.astype(float)
    shrink = lambda x, b: np.sign(x) * np.maximum(np.abs(x) - np.abs(x) ** (p - 1) / b, 0)
    for _ in range(iters):
        Q = np.clip(np.round(W / s + z), 0, qmax)
        We = shrink(W - deq(Q, s, z), beta)                       # sparse error estimate (prox of l_p)
        z = np.mean(Q - (W - We) / s, axis=1, keepdims=True)      # closed-form zero-point update
        beta *= kappa
    return deq(np.clip(np.round(W / s + z), 0, qmax), s, z)

s, z = init(W)
rtn = deq(np.clip(np.round(W / s) + z, 0, qmax), s, z)
for name, Wq in [("RTN (min-max)", rtn), ("HQQ", hqq(W))]:
    e = W - Wq
    print(f"{name:13s} weight MSE {np.mean(e**2):.3e}   mean |error| {np.mean(np.abs(e)):.3e}")
```

```text
RTN (min-max) weight MSE 1.097e-05   mean |error| 2.735e-03
HQQ           weight MSE 1.003e-05   mean |error| 2.602e-03
```

HQQ’s quality sits between RTN and GPTQ at 4 bits and degrades faster below; its niche is speed and the absence of data — quantize a 70 B model in minutes, then fine-tune adapters on top (Chapter 12).

<details class="walk" id="walk-hqq" data-walk="llmq/hqq"><summary>HQQ: a robust fit without calibration data</summary></details>

## Dense-and-sparse: SpQR and SqueezeLLM

{% include spec.html id="spqr" %}

A few weights are far more sensitive than the rest — those in outlier input channels, and isolated ones with large Hessian-weighted error. **SpQR** (Dettmers et al., 2023) runs GPTQ but pulls out weights whose quantization error exceeds a threshold into a sparse FP16 matrix (well under 1 % of weights), and quantizes the group statistics themselves to 3 bits. **SqueezeLLM** (Kim et al., 2023) uses a sensitivity-weighted k-means (weights by the diagonal Fisher) to place non-uniform levels, plus the same dense-and-sparse split. Both reach near-lossless 3–4 bits but need custom sparse+dense kernels — a reason they influenced later methods more than they shipped.

<details class="walk" id="walk-spqr" data-walk="llmq/spqr"><summary>SpQR and SqueezeLLM: keep the few sensitive weights exact</summary></details>

## Incoherence and vector quantization

{% include spec.html id="quip" %}

Two ideas power the best 2–3-bit methods. **Incoherence processing** (QuIP, Chee et al., 2023): multiply $W$ on both sides by random orthogonal matrices (fast random Hadamard transforms in QuIP#) and $X$ by their inverses. The function is unchanged, but the weights become “incoherent” — no entry is much larger than average, the distribution becomes nearly Gaussian, and outliers disappear. **Vector quantization**: quantize groups of $d$ weights jointly against a codebook of $2^{bd}$ points. In $d$ dimensions the best codebooks pack space more efficiently than a product of scalar grids (the *space-filling* or *granular* gain), and they can shape the codebook to the distribution.

```python
import numpy as np
rng = np.random.default_rng(3)
w = rng.standard_normal(200_000)                    # incoherent (Gaussian-like) weights

def kmeans(V, k, iters=25):
    C = V[rng.choice(len(V), k, replace=False)]
    for _ in range(iters):
        a = ((V[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.stack([V[a == i].mean(0) if (a == i).any() else C[i] for i in range(k)])
    return C, a

sq = lambda x, y: 10 * np.log10((x ** 2).sum() / ((x - y) ** 2).sum())
q = np.clip(np.round(w / (1.71 / 1.5)), -2, 1) * (1.71 / 1.5)                    # scalar 2-bit, ACIQ-clipped
print(f"scalar 2-bit uniform          : {sq(w, q):5.2f} dB")
for d in (1, 2, 4):                                                              # 2 bits per weight -> 4^d centroids
    V = w[: (60_000 // d) * d].reshape(-1, d)
    C, a = kmeans(V, 4 ** d)
    print(f"k-means VQ, d={d}, {4**d:3d} centroids : {sq(V, C[a]):5.2f} dB  (2 bits/weight)")
```

```text
scalar 2-bit uniform          :  8.20 dB
k-means VQ, d=1,   4 centroids :  9.31 dB  (2 bits/weight)
k-means VQ, d=2,  16 centroids :  9.59 dB  (2 bits/weight)
k-means VQ, d=4, 256 centroids : 10.50 dB  (2 bits/weight)
```

Read the rows in order. A 1-D k-means codebook (Lloyd–Max, a non-uniform scalar quantizer) already beats the uniform grid by placing levels where the Gaussian has mass — the *shaping* gain. Quantizing pairs, then quadruples, of weights jointly adds roughly 0.3 and then 0.9 dB more at the same 2 bits per weight — the *granular* gain of better space packing. Small per weight, but at 2 bits per weight a decibel is the difference between a usable and an unusable model. **QuIP#** (Tseng et al., 2024) uses the 8-dimensional **E8 lattice** (the densest packing in 8-D) as a codebook that needs no lookup table; **QTIP** (Tseng et al., 2024) replaces explicit codebooks with **trellis-coded quantization**, reaching effective dimensions above 100 with a hardware-friendly bit-shift trellis that decodes in registers. QTIP is the basis of the EXL3 format.

<details class="walk" id="walk-quip" data-walk="llmq/quip"><summary>QuIP# and QTIP: mix the weights, then round them in groups</summary></details>

{% include spec.html id="aqlm" %}

**AQLM** (Egiazarian et al., 2024) is **additive** VQ: each group of 8 weights is the *sum* of one codeword from each of $M$ learned codebooks (e.g. $M = 1$ codebook of $2^{16}$ entries for 2 bits per weight), learned by beam search over codes and Adam over codebooks to minimise the layer output error. **PV-tuning** (Malinovskii et al., 2024) then fine-tunes the discrete codes and continuous codebooks end to end. AQLM + PV-tuning sits on the Pareto frontier around 2 bits per weight; the costs are hours to days of calibration and decoding kernels that are lookup-bound — check tokens per second, not just gigabytes.

<details class="walk" id="walk-aqlm" data-walk="llmq/aqlm"><summary>AQLM: a group of weights as a sum of code words</summary></details>

## GGUF k-quants and the importance matrix

{% include spec.html id="gguf" %}

llama.cpp’s GGUF formats are the most-used quantized LLM formats in the world (on CPUs, Apple silicon and consumer GPUs). The **k-quants** (2023) are two-level block formats: a **super-block of 256 weights** holds sub-blocks of 16 or 32 weights, each with its own 4–8-bit scale (and min), and the super-block holds FP16 scales for those scales. Mixtures (`Q4_K_M`, `Q5_K_S`, …) assign different k-quants to different tensors — e.g. more bits for `attn_v` and `ffn_down`, which are more sensitive. The **importance matrix** (imatrix) adds an AWQ-flavoured twist: run calibration text through the model, accumulate the squared activations per input channel, and weight each weight’s quantization error by its channel’s importance when choosing the block scales; the IQ formats (`IQ2_XS`, `IQ3_S`, …) add lattice-like codebooks and require it.

```python
# Bits per weight of llama.cpp block formats, from their C struct layouts (bytes per block).
QK_K = 256
blocks = {
    "Q8_0": (32, 2 + 32),                                       # fp16 d, 32 int8
    "Q4_0": (32, 2 + 16),                                       # fp16 d, 32 nibbles
    "Q2_K": (QK_K, QK_K // 16 + QK_K // 4 + 2 + 2),             # 4-bit scales+mins, 2-bit q, fp16 d, dmin
    "Q3_K": (QK_K, QK_K // 8 + QK_K // 4 + 12 + 2),             # hmask, low 2 bits, 6-bit scales, d
    "Q4_K": (QK_K, 2 + 2 + 12 + QK_K // 2),                     # d, dmin, 6-bit scales+mins, nibbles
    "Q5_K": (QK_K, 2 + 2 + 12 + QK_K // 8 + QK_K // 2),         # + high-bit mask
    "Q6_K": (QK_K, QK_K // 2 + QK_K // 4 + QK_K // 16 + 2),     # low 4 bits, high 2 bits, int8 scales, d
}
for name, (n, nbytes) in blocks.items():
    print(f"{name}: {nbytes:3d} bytes per {n:3d} weights = {8 * nbytes / n:.4f} bits/weight")
```

```text
Q8_0:  34 bytes per  32 weights = 8.5000 bits/weight
Q4_0:  18 bytes per  32 weights = 4.5000 bits/weight
Q2_K:  84 bytes per 256 weights = 2.6250 bits/weight
Q3_K: 110 bytes per 256 weights = 3.4375 bits/weight
Q4_K: 144 bytes per 256 weights = 4.5000 bits/weight
Q5_K: 176 bytes per 256 weights = 5.5000 bits/weight
Q6_K: 210 bytes per 256 weights = 6.5625 bits/weight
```

```bash
# llama.cpp: convert, compute an importance matrix on in-domain text, quantize
python convert_hf_to_gguf.py ./my-model --outtype f16 --outfile my-model-f16.gguf
./llama-imatrix -m my-model-f16.gguf -f calibration.txt -o imatrix.dat
./llama-quantize --imatrix imatrix.dat my-model-f16.gguf my-model-Q4_K_M.gguf Q4_K_M
```

{% include recipe.html id="llm-cpu" %}

<details class="walk" id="walk-gguf" data-walk="llmq/gguf"><summary>GGUF Q4_K: scales that are quantized themselves</summary></details>

## AutoRound

{% include spec.html id="autoround" %}

AutoRound (Cheng et al., Intel, 2023) is AdaRound adapted to LLMs: per transformer block, learn a rounding offset $v \in [-0.5, 0.5]$ for every weight and min/max clipping scalars per group, by **signed gradient descent** (the update uses only the sign of the gradient, with a fixed step and few hundred iterations) on the block’s output error. Signed SGD is well suited to a bounded search space and converges in ~200 steps per block. AutoRound frequently matches or beats GPTQ at 4 bits and does better at 2–3 bits, and it exports to GPTQ, AWQ, GGUF and its own format, so the result runs on existing kernels.

```python
# no-run — needs a model download and a GPU for reasonable speed
from transformers import AutoModelForCausalLM, AutoTokenizer
from auto_round import AutoRound

name = "Qwen/Qwen3-8B"
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto")
tok = AutoTokenizer.from_pretrained(name)
ar = AutoRound(model, tok, bits=4, group_size=128, sym=True)        # ~200 iters / block by default
ar.quantize_and_save("./qwen3-8b-w4g128", format="auto_gptq")       # or "auto_round", "auto_awq", "gguf:q4_k_m"
```

<details class="walk" id="walk-autoround" data-walk="llmq/autoround"><summary>AutoRound: learn the rounding with the sign of the gradient</summary></details>

## EXL2 and EXL3: any average bit-rate

{% include spec.html id="exl" %}

ExLlamaV2’s **EXL2** format quantizes with GPTQ-style error feedback but lets each layer — and groups within layers — use a different bit-width (2, 3, 4, 5, 6, 8), chosen by measuring the error each choice causes, to hit an arbitrary *average* such as 3.25 or 4.65 bits per weight. You choose the model size that fits your VRAM and the format spends the bits where they matter most — arbitrary bit-width (Chapter 5) and mixed precision (Chapter 9) in one artefact. **EXL3** (2025) keeps the variable rate but replaces scalar rounding with QTIP trellis codes, improving quality most below 4 bits.

<details class="walk" id="walk-exl" data-walk="llmq/exl"><summary>EXL2 and EXL3: any average bit-rate</summary></details>

## GPTQ on convolutions

GPTQ was published for language models, at **W4A16**: 4-bit weights, 16-bit activations, groups of 128. Nothing in the algorithm is about language. It needs a weight matrix and the inputs that multiply it. This section shows how to give it a convolution, what changes, and what you gain.

### A convolution is a linear layer on patches

Take every position where the kernel lands, flatten the patch of input under it into a column, and call the matrix of all columns $X$. Flatten each output channel’s kernel into a row and call that $W$. Then the convolution is $WX$. PyTorch calls the first step `unfold`.

| Layer | Rows of W | Inputs per row | Hessian | Note |
|---|---|---|---|---|
| Linear | $d_{out}$ | $d_{in}$ | one, $d_{in} \times d_{in}$ | the LLM case |
| Conv k×k | $C_{out}$ | $C_{in}k^2$ | one, e.g. 256·9 = 2,304 wide | each image gives thousands of columns |
| Pointwise 1×1 | $C_{out}$ | $C_{in}$ | one | identical to a linear layer |
| Grouped, g groups | $C_{out}/g$ per group | $C_{in}k^2/g$ | g small ones | run group by group |
| Depthwise k×k | 1 per channel | $k^2$ = 9 | one 9×9 per channel | few weights to compensate with |

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

def columns(conv, x):                                             # (groups, inputs per output, positions)
    p = F.unfold(x, conv.kernel_size, conv.dilation, conv.padding, conv.stride)
    n, _, l = p.shape
    return p.reshape(n, conv.groups, -1, l).permute(1, 2, 0, 3).flatten(2)

@torch.no_grad()
def gptq_conv(conv, x, bits=4, damp=.01, nearest=False):
    X, qmax = columns(conv, x), 2 ** (bits - 1) - 1
    W = conv.weight.reshape(conv.groups, conv.out_channels // conv.groups, -1).double().clone(); Q = W.clone()
    for g in range(conv.groups):
        w, Xg = W[g], X[g].double(); s = w.abs().amax(1) / qmax    # one scale per output channel, as NPUs expect
        rnd = lambda v: (v / s).round().clamp(-qmax - 1, qmax) * s
        H = 2 * Xg @ Xg.T / Xg.shape[1]; H += damp * H.diag().mean() * torch.eye(len(H), dtype=H.dtype)
        U = torch.linalg.cholesky(torch.linalg.inv(H)).T
        for j in range(w.shape[1]):
            Q[g, :, j] = rnd(w[:, j])
            if not nearest: w[:, j + 1:] -= torch.outer((w[:, j] - Q[g, :, j]) / U[j, j], U[j, j + 1:])
    out = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, conv.dilation, conv.groups, bias=False)
    out.weight.copy_(Q.reshape(conv.weight.shape).float()); return out

smooth = lambda c: F.avg_pool2d(torch.randn(16, c, 34, 34), 3, 1) * 3     # neighbouring pixels are correlated, as in real feature maps
mix = nn.Conv2d(16, 32, 1); x = F.relu(mix(smooth(16))).detach(); xt = F.relu(mix(smooth(16))).detach()   # calibration, test
cases = {"standard 3x3": nn.Conv2d(32, 32, 3, padding=1, bias=False), "pointwise 1x1": nn.Conv2d(32, 32, 1, bias=False),
         "depthwise 3x3": nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False)}
c = cases["standard 3x3"]; W, X = c.weight.reshape(32, -1), columns(c, x)[0]
print("conv(x) equals W @ patches:", torch.allclose(c(x).permute(1, 0, 2, 3).flatten(1), W @ X, atol=1e-5), "| X is", tuple(X.shape))
for name, c in cases.items():
    y = c(xt); e = lambda q: ((q(xt) - y).pow(2).sum() / y.pow(2).sum()).item()
    a, b = e(gptq_conv(c, x, nearest=True)), e(gptq_conv(c, x))
    print(f"{name:14s} W4 output error on new images: nearest {a:.5f} -> GPTQ {b:.5f}  ({a / b:.1f}x lower)")
```

```text
conv(x) equals W @ patches: True | X is (288, 16384)
standard 3x3   W4 output error on new images: nearest 0.00612 -> GPTQ 0.00175  (3.5x lower)
pointwise 1x1  W4 output error on new images: nearest 0.00555 -> GPTQ 0.00240  (2.3x lower)
depthwise 3x3  W4 output error on new images: nearest 0.00635 -> GPTQ 0.00211  (3.0x lower)
```

Four details matter in practice.

- **Subsample positions.** One 224-pixel image gives up to 50,176 columns, and neighbours are nearly identical. A few hundred random positions per image, over 128 to 512 images, is plenty.
- **One scale per output channel.** Most NPUs and CNN runtimes have no group-wise scales. Keep GPTQ’s per-row scale; act-order is then free, because no groups are broken up.
- **Fold BatchNorm first**, or quantize the convolution and fold later, but keep it the same way in calibration and deployment.
- **Use the inputs of the already-quantized network**, as GPTAQ does, and end with bias correction.

### What it buys, measured

{% include xres.html rows="w4-rtn-mse,w4-rtn-mse-bc,w4-gptq,w4-gptq-bc,w3-rtn-mse-bc,w3-gptq-bc,w2-rtn-mse-bc,w2-gptq-bc" cap="GPTQ on CNN weights, 4 to 2 bits" %}

- **At 4 bits nothing we tried beat GPTQ.** Learned rounding ([AdaRound](06_classic_ptq.md)) reached {{ site.data.crossover.resnet18.rows["w4-adaround-bc"].top1 }} % top-1 on ResNet-18 against {{ site.data.crossover.resnet18.rows["w4-gptq-bc"].top1 }} %, and tied on MobileNetV2, with a short training run of 600 steps per layer. Nearest rounding is unusable without bias correction and respectable with it.
- **MobileNetV2 stays harder.** A depthwise channel has nine weights and nine inputs, so there is little to compensate with. If a few points matter, keep the depthwise layers at 8 bits; they hold a small share of the weights.
- **Below 4 bits the gap widens.** At 3 bits, ResNet-18 keeps {{ site.data.crossover.resnet18.rows["w3-gptq-bc"].top1 }} % top-1 with GPTQ and {{ site.data.crossover.resnet18.rows["w3-rtn-mse-bc"].top1 }} % with nearest rounding, from {{ site.data.crossover.resnet18.rows["fp32"].top1 }} % in FP32. At 2 bits GPTQ still delivers a working network ({{ site.data.crossover.resnet18.rows["w2-gptq-bc"].top1 }} %), and nearest rounding does not.
- **MobileNetV2 stops at 4 bits.** At 3 bits it falls to {{ site.data.crossover.mobilenetv2.rows["w3-gptq-bc"].top1 }} %, and at 2 bits next to nothing is left. For depthwise networks below 4 bits, train with the quantizer in the loop ([Chapter 10](10_qat.md)).

### Which datatype is this for?

On an LLM, W4A16 is popular because decoding is limited by memory traffic. A CNN reuses each weight at thousands of positions, so weight traffic is rarely the limit and W4A16 mostly shrinks the file. For CNNs the useful target is **W4A8**: INT4 weights and INT8 activations, on NPUs that have such a mode (check yours; many do not speed up over W8A8). GPTQ produces the weights; the activations get ordinary static INT8 calibration ([Chapter 4](04_calibration.md)).

<div class="callout warn"><span class="ct">Two different methods are called GPTQ</span>
<p>In Sony’s <a href="https://sony.github.io/model_optimization/">Model Compression Toolkit</a>, GPTQ means <strong>Gradient-based</strong> Post-Training Quantization. It learns rounding offsets by gradient descent against the float network, which makes it a relative of AdaRound and BRECQ, and it has supported CNNs from the start. The GPTQ of this chapter (Frantar et al., 2022) uses a Hessian and no gradient steps. When a vendor says “we support GPTQ for CNNs”, ask which one. Both are reasonable, but their run time, hyper-parameters and failure modes differ.</p>
</div>

### Which other methods here carry over?

| Method | On CNNs | Why |
|---|---|---|
| GPTQ, GPTAQ | yes | only needs weights and layer inputs |
| AutoRound | yes | it is AdaRound with signed gradients; most tools accept `Conv2d` or need a small wrapper |
| AWQ | little gain | it protects channels with very large activations. After BatchNorm and ReLU, channels are far more even |
| HQQ | possible | needs small groups to shine; per-channel scales leave it little to optimise |
| SpQR | rarely | a sparse side matrix is slow on NPUs |
| AQLM, QuIP# | niche | product quantization was used on ResNet-50 in 2019, before LLMs (Chapter 15). Decoding a codebook costs more than a CNN saves in traffic |
| GGUF, EXL | no | file formats of LLM runtimes |

## Choosing a weight-only method

| Method | Data | Time (70 B) | 4-bit quality | 3-bit | 2-bit | Kernels |
|---|---|---|---|---|---|---|
| RTN g128 | none | minutes | small loss | poor | unusable | everywhere |
| HQQ | none | minutes | small loss | moderate | poor | torch, Marlin |
| AWQ | calib | ~1 h | near-lossless | moderate | poor | everywhere (W4A16) |
| GPTQ (act-order) | calib | hours | near-lossless | good | poor | everywhere |
| AutoRound | calib | hours | near-lossless | good | fair | exports GPTQ/AWQ/GGUF |
| GGUF k-quants + imatrix | calib | minutes | near-lossless (Q4_K_M) | good (Q3_K / IQ3) | fair (IQ2) | llama.cpp |
| EXL2 / EXL3 | calib | hours | near-lossless | good | fair–good (EXL3) | ExLlama |
| QuIP# / QTIP | calib | hours–day | near-lossless | very good | good | custom |
| AQLM + PV | fine-tune | day(s) | near-lossless | very good | best | custom, lookup-bound |

“Near-lossless” means within roughly a point on average across standard benchmarks for 7–70 B models in the papers and community evaluations; reasoning and long-context tasks degrade first — measure them (Chapter 22).

```python
# no-run — llm-compressor (vLLM project): GPTQ W4A16 in one call, saved in compressed-tensors format
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"], dampening_frac=0.01)
oneshot(model="meta-llama/Llama-3.1-8B-Instruct", dataset="open_platypus", recipe=recipe,
        max_seq_length=2048, num_calibration_samples=512, output_dir="Llama-3.1-8B-Instruct-W4A16")
# serve: vllm serve Llama-3.1-8B-Instruct-W4A16
```

{% include recipe.html id="llm-local" %}

{% include recipe.html id="llm-extreme" %}

<div class="callout ponder"><span class="ct">Open question</span>
<p>Every method here fits the layer-wise objective $\Vert WX - \hat WX\Vert^2$, which treats all output dimensions and all calibration tokens equally. End-to-end methods (PV-tuning, QAT, QAD) consistently do better below 3 bits. Is the remaining gap at 4 bits “free” — reachable with a better layer-wise objective — or does it require seeing the whole network?</p>
</div>

## Key Takeaways

- Weight-only quantization speeds memory-bound decode and makes models fit; it does not reduce math.
- The shared objective is the layer output error; its Hessian $XX^\top$ couples input channels, which rounding to nearest ignores.
- GPTQ quantizes column by column and compensates with the Cholesky factor of $H^{-1}$; act-order and lazy block updates make it accurate and fast.
- AWQ scales up the input channels with large activations so their weights round more finely; a one-parameter grid search per layer.
- HQQ is calibration-free and fast; SpQR and SqueezeLLM keep a sparse set of sensitive weights in FP16.
- Below 3 bits, incoherence (Hadamard) plus vector/trellis/additive codebooks (QuIP#, QTIP, AQLM) win; GGUF k-quants and EXL2/EXL3 make fractional bit-rates practical.
- GPTAQ matches the original output from the inputs the quantized network really delivers. It is GPTQ started from shifted weights.
- A convolution is a linear layer on unfolded patches, so GPTQ runs on CNNs. Use per-channel scales, sample positions, finish with bias correction, and target W4A8.

## Check Yourself

<details class="check"><summary>Why can GPTQ use one inverse Hessian for every row of W?</summary>
<p>$H = XX^\top$ depends only on the inputs, which every output row shares. Quantizing all rows column by column in the same order means each row’s OBS update uses the same $H^{-1}$ (and its Cholesky factor), so the cost is $O(d_{\text{in}}^3)$ once rather than per row.</p></details>
<details class="check"><summary>What does act-order change, and what does it cost at inference?</summary>
<p>It quantizes the columns with the largest $\operatorname{diag}(H)$ first, while many unquantized columns remain to absorb their errors. If groups follow the permuted order, the kernel needs a per-column group index (<code>g_idx</code>) gather; “static groups” compute group scales in the original order to avoid that cost.</p></details>
<details class="check"><summary>AWQ scales salient input channels by s &gt; 1. Why does that reduce their error if the grid also stretches?</summary>
<p>With group-wise scales, the group’s scale is set by its maximum. Scaling a few channels up makes their weights larger relative to the grid step, so their relative rounding error falls by ~1/s, while the other weights in the group lose a little resolution — a good trade when the scaled channels carry most of the output energy (large activations).</p></details>
<details class="check"><summary>What is the bits-per-weight of Q4_K, and where does the half bit go?</summary>
<p>144 bytes per 256 weights = 4.5 bpw: 128 bytes of 4-bit codes, 12 bytes of 6-bit sub-block scales and mins (8 sub-blocks of 32), and 4 bytes for the FP16 super-block scale and min.</p></details>
<details class="check"><summary>Why do vector quantizers beat scalar ones at the same bits per weight?</summary>
<p>A $d$-dimensional codebook can place its $2^{bd}$ points to fill space more efficiently (granular gain — e.g. the E8 lattice) and to follow the joint distribution (shaping gain), rather than being restricted to a Cartesian product of scalar grids. The gain grows with dimension; QTIP’s trellis reaches very high effective dimension cheaply.</p></details>
<details class="check"><summary>GPTQ needs a Hessian of the layer inputs. What are the “inputs” of a 3×3 convolution with 64 input channels, and of a depthwise one?</summary>
<p>For the standard convolution, each output value is a dot product of 64·9 = 576 weights with a flattened patch, so the Hessian is 576×576 and shared by all output channels. For the depthwise one, each channel sees only its own 9 inputs, so there is one 9×9 Hessian per channel.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| GPTQ | Frantar et al., ICLR 2023 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | Algorithm, Cholesky trick, lazy batches |
| Optimal Brain Compression (OBQ) | Frantar & Alistarh, NeurIPS 2022 | [arXiv:2208.11580](https://arxiv.org/abs/2208.11580) | OBS for quantization |
| AWQ | Lin et al., MLSys 2024 | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) | Activation-aware scaling |
| Half-Quadratic Quantization of Large Machine Learning Models | Badri & Shaji, 2023 | [blog](https://mobiusml.github.io/hqq_blog/) | HQQ solver |
| SpQR | Dettmers et al., 2023 | [arXiv:2306.03078](https://arxiv.org/abs/2306.03078) | Dense-and-sparse |
| SqueezeLLM | Kim et al., ICML 2024 | [arXiv:2306.07629](https://arxiv.org/abs/2306.07629) | Sensitivity-weighted k-means |
| QuIP | Chee et al., NeurIPS 2023 | [arXiv:2307.13304](https://arxiv.org/abs/2307.13304) | Incoherence processing |
| QuIP# | Tseng et al., ICML 2024 | [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) | Hadamard incoherence, E8 lattice |
| QTIP | Tseng et al., NeurIPS 2024 | [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) | Trellis-coded quantization |
| AQLM | Egiazarian et al., ICML 2024 | [arXiv:2401.06118](https://arxiv.org/abs/2401.06118) | Additive VQ |
| PV-Tuning | Malinovskii et al., NeurIPS 2024 | [arXiv:2405.14852](https://arxiv.org/abs/2405.14852) | End-to-end fine-tuning of codes |
| k-quants | llama.cpp PR #1684, 2023 | [github](https://github.com/ggml-org/llama.cpp/pull/1684) | K-quant block layouts |
| AutoRound (SignRound) | Cheng et al., 2023 | [arXiv:2309.05516](https://arxiv.org/abs/2309.05516) | Signed-gradient rounding |
| ExLlamaV3 | turboderp, 2025 | [github](https://github.com/turboderp-org/exllamav3) | EXL3 |
| llm-compressor | vLLM project | [github](https://github.com/vllm-project/llm-compressor) | Production GPTQ/AWQ pipeline |
| GPTAQ | Li et al., ICML 2025 | [arXiv:2504.02692](https://arxiv.org/abs/2504.02692) | Asymmetric calibration; ViT and LLM results |
| Optimal Brain Compression (OBQ) | Frantar & Alistarh, NeurIPS 2022 | [arXiv:2208.11580](https://arxiv.org/abs/2208.11580) | The CNN ancestor of GPTQ |
| Model Compression Toolkit: GPTQ (gradient-based) | Sony | [docs](https://sony.github.io/model_optimization/model_compression_toolkit/gptq/) | The other method of the same name |

---

**Next:** [Chapter 8 — Outliers, Rotations & W4A4](08_outliers_and_w4a4.md) — quantizing the activations too: smoothing, rotating and block-scaling outliers away so that the matmul itself can run in 8 or 4 bits.

[← Back to Contents](./README.md)
