---
title: "Calibration & Range Estimation"
description: "How to choose the range that sets a quantizer's scale: min–max and EMA observers, percentile, KL-divergence (entropy) calibration, MSE grid search, ACIQ's closed form, outlier-aware decomposition (LLM.int8()) and outlier channel splitting — with code and a live bench."
techniques: [minmax, pct, kl, mse, aciq, oclip, ocs]
related:
  - { id: langmod-quant, why: "Calibration for transformer activations specifically." }
  - { id: weight-analysis, why: "Per-channel histograms for finding the tensors that need careful calibration." }
---

[← Back to Contents](./README.md)

# Calibration & Range Estimation

> **The one-sentence version:** Calibration picks the clipping range of each tensor by trading clipping error on the rare large values against rounding error on everything else — and the best trade depends on the bit-width, the distribution’s tails, and what you are trying to preserve.

Chapter 3 ended with a single knob — the range $[\alpha, \beta]$ — that sets the scale. Calibration is choosing it. For weights the data is known exactly; for activations you run a few hundred representative inputs through the network, collect statistics at every quantizer, and apply one of the methods below. Seven of the Table’s techniques live here, plus two learned variants (LSQ and PACT) that belong to QAT and are covered in Chapter 10.

## The U-curve

Fix a symmetric quantizer at clip $c$. As $c$ grows, clipping error falls and rounding error rises as $c^2$. Their sum is U-shaped, and the minimum sits at a ratio $c/\sigma$ that depends on bits and on how heavy the tails are.

```python
import numpy as np
rng = np.random.default_rng(0)
data = {"Gaussian": rng.standard_normal(200_000), "Laplace": rng.laplace(size=200_000) / np.sqrt(2)}

def mse_at(x, c, bits):
    q = 2 ** (bits - 1) - 1; s = c / q
    return ((x - np.clip(np.round(x / s), -q, q) * s) ** 2).mean()

print("best clip c/sigma (min-MSE) and the MSE penalty of using max|x| instead")
for name, x in data.items():
    for bits in (3, 4, 6, 8):
        cs = np.linspace(0.5, np.abs(x).max(), 400)
        e = np.array([mse_at(x, c, bits) for c in cs])
        c_best = cs[e.argmin()]
        print(f"{name:8s} {bits} bits: c* = {c_best:4.2f} sigma   max|x| = {np.abs(x).max():4.2f}   "
              f"MSE(max)/MSE(c*) = {mse_at(x, np.abs(x).max(), bits) / e.min():5.2f}x")
```

```text
best clip c/sigma (min-MSE) and the MSE penalty of using max|x| instead
Gaussian 3 bits: c* = 1.95 sigma   max|x| = 4.73   MSE(max)/MSE(c*) =  4.40x
Gaussian 4 bits: c* = 2.47 sigma   max|x| = 4.73   MSE(max)/MSE(c*) =  2.93x
Gaussian 6 bits: c* = 3.26 sigma   max|x| = 4.73   MSE(max)/MSE(c*) =  1.80x
Gaussian 8 bits: c* = 4.01 sigma   max|x| = 4.73   MSE(max)/MSE(c*) =  1.29x
Laplace  3 bits: c* = 2.49 sigma   max|x| = 8.29   MSE(max)/MSE(c*) =  5.17x
Laplace  4 bits: c* = 3.45 sigma   max|x| = 8.29   MSE(max)/MSE(c*) =  3.88x
Laplace  6 bits: c* = 5.22 sigma   max|x| = 8.29   MSE(max)/MSE(c*) =  2.00x
Laplace  8 bits: c* = 6.86 sigma   max|x| = 8.29   MSE(max)/MSE(c*) =  1.28x
```

At 8 bits, clipping hardly matters; at 4 bits, the naive range wastes a large factor of MSE; heavier tails want a wider clip in absolute terms but a narrower one relative to the maximum. Every method below is a different way to find the bottom of this curve — or a different definition of “error”.

<div class="lab" data-lab="calib" id="lab-calib"><noscript>Interactive lab: a histogram of Gaussian, Laplace, outlier-laden or post-ReLU data with the clip threshold chosen by min–max, percentile, MSE, KL or ACIQ, and the SQNR each achieves.</noscript></div>

## Min–max and EMA

{% include spec.html id="minmax" %}

The **min–max observer** records the smallest and largest value seen. For weights it is exact and usually right at 8 bits. For activations it has two problems: one outlier in one calibration sample sets the range for every future input, and running min/max over many batches only ever *grows*. The **moving-average** observer (TFLite, PyTorch’s `MovingAverageMinMaxObserver`) smooths per-batch extremes with an EMA so that a single extreme batch is diluted — the standard observer during QAT, where ranges must track weights that are still changing.

```python
import numpy as np
rng = np.random.default_rng(1)

class MinMax:
    def __init__(self): self.lo, self.hi = np.inf, -np.inf
    def __call__(self, x): self.lo, self.hi = min(self.lo, x.min()), max(self.hi, x.max())

class EMAMinMax:
    def __init__(self, momentum=0.01): self.m, self.lo, self.hi = momentum, None, None
    def __call__(self, x):
        if self.lo is None: self.lo, self.hi = x.min(), x.max(); return
        self.lo += self.m * (x.min() - self.lo); self.hi += self.m * (x.max() - self.hi)

mm, ema = MinMax(), EMAMinMax()
for step in range(500):
    x = rng.standard_normal(4096)
    if step == 137: x[0] = 40.0                      # one corrupted sample
    mm(x); ema(x)
print(f"min-max range  : [{mm.lo:6.2f}, {mm.hi:6.2f}]")
print(f"EMA range      : [{ema.lo:6.2f}, {ema.hi:6.2f}]   (typical batch max is about 3.7)")
```

```text
min-max range  : [ -4.81,  40.00]
EMA range      : [ -3.64,   3.67]   (typical batch max is about 3.7)
```

<details class="walk" id="walk-minmax" data-walk="calib/minmax"><summary>Min–max, per tensor: a conv weight from float32 to int8</summary></details>

<details class="walk" id="walk-ema" data-walk="calib/ema"><summary>Min–max with a moving average: an activation range from calibration batches</summary></details>

## Percentile

{% include spec.html id="pct" %}

Clip at the $p$-th percentile of $\vert x\vert$ (99.9 %, 99.99 %, 99.999 %) collected over the calibration set. Simple, robust to single outliers, and the right first try for post-ReLU CNN activations and vision transformers. Its weakness is the knob: the best percentile depends on bit-width and on the tensor, so production calibrators (TensorRT, ModelOpt) usually offer percentile *alongside* entropy and MSE and let you sweep.

<details class="walk" id="walk-pct" data-walk="calib/pct"><summary>Percentile clipping: give up the tail to resolve the bulk</summary></details>

## KL-divergence (entropy) calibration

{% include spec.html id="kl" %}

Introduced in TensorRT’s INT8 calibrator (Migacz, 2017), entropy calibration asks a different question: which threshold makes the **quantized distribution** look most like the original? It builds a histogram of $\vert x\vert$, and for each candidate threshold folds the tail into the last bin, merges bins into the 128 levels INT8 can represent, expands them back, and measures KL divergence.

<figure class="algo" data-intro="TensorRT-style entropy calibration for one activation tensor. The reference distribution P keeps the clipped tail (folded into its last bin); the candidate Q does not — that asymmetry is what penalises clipping.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">KL-divergence calibration (entropy calibrator)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>calibration activations x, histogram bins B = 2048, levels L = 128 (INT8)</div>
<ol class="algo-lines">
<li data-note="One pass over the calibration set: histogram of |x| from 0 to max|x| with B bins.">h ← histogram(|x|, B bins over [0, max|x|])</li>
<li data-note="Try every threshold from L bins (no merging needed) up to all B bins.">for i ← L … B:</li>
<li class="i1" data-note="Reference: the first i bins, with every count beyond the threshold added to the last bin — clipping moves mass, it does not delete it.">P ← h[0:i] ;  P[i−1] += Σ h[i:B]</li>
<li class="i1" data-note="Candidate: merge the original first i bins (without the folded tail) into L groups and spread each group’s count evenly over its non-empty bins.">Q ← expand(merge(h[0:i], L)) <i>▷ tail NOT folded in</i></li>
<li class="i1" data-note="Normalise both into distributions and score the threshold.">d[i] ← KL(P / ΣP ‖ Q / ΣQ)</li>
<li data-note="The best threshold minimises divergence; the clip value is the upper edge of that bin.">i* ← argmin d ;  c ← (i* + 0.5) · bin width</li>
</ol>
<div class="algo-sig"><b>out</b>clip c; scale s = c / 127</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

```python
import numpy as np
rng = np.random.default_rng(2)

def kl_threshold(x, bits=8, nbins=2048):
    levels = 2 ** (bits - 1); ax = np.abs(x[x != 0])
    hist, edges = np.histogram(ax, bins=nbins, range=(0, ax.max()))
    best, best_i = np.inf, nbins
    for i in range(levels, nbins + 1):
        P = hist[:i].astype(float).copy(); P[-1] += hist[i:].sum()
        Q = np.zeros(i); chunks = np.array_split(np.arange(i), levels)
        for idx in chunks:
            nz = hist[idx] > 0
            if nz.any(): Q[idx[nz]] = hist[idx].sum() / nz.sum()
        P /= P.sum(); Q /= Q.sum(); m = P > 0
        d = (P[m] * np.log(P[m] / np.maximum(Q[m], 1e-9))).sum()
        if d < best: best, best_i = d, i
    return (best_i + 0.5) * (edges[1] - edges[0])

for name, x in [("Gaussian", rng.standard_normal(100_000)), ("Laplace", rng.laplace(size=100_000) / np.sqrt(2))]:
    c = kl_threshold(x)
    print(f"{name:8s} INT8 KL threshold = {c:.2f}   (max|x| = {np.abs(x).max():.2f},  99.99th pct = {np.percentile(np.abs(x), 99.99):.2f})")
```

```text
Gaussian INT8 KL threshold = 4.12   (max|x| = 4.92,  99.99th pct = 3.96)
Laplace  INT8 KL threshold = 6.89   (max|x| = 8.49,  99.99th pct = 6.59)
```

On smooth, unimodal tensors like these, KL lands within a few percent of the 99.99th percentile and of the INT8 MSE optimum (c* ≈ 4.0 σ for the Gaussian above). It differs where the histogram is lumpy: because it scores the *shape* of the bulk rather than the squared error of the tail, it will happily clip a small cluster of large values that a squared-error criterion would keep — fine for classification CNNs, and a known way to break LLM activations whose rare large values carry meaning.

<details class="walk" id="walk-kl" data-walk="calib/kl"><summary>KL calibration: compare the histogram before and after</summary></details>

## MSE grid search

{% include spec.html id="mse" %}

Search a grid of clip ratios (typically 100 candidates between 0.3·max and max) and keep the one with the smallest mean-squared quantization error. It optimises exactly the U-curve above, needs no data for weights, and parallelises trivially over channels or blocks. In 2025–26 it became the most important calibrator in LLM practice for a reason Chapter 2 hinted at: **block-scaled FP4**. Choosing each NVFP4 block’s FP8 scale by MSE search instead of by the block maximum recovers a measurable share of the gap to BF16 for free.

```python
import numpy as np, ml_dtypes as md
rng = np.random.default_rng(3)
FP4 = np.array(sorted({float(v) for v in np.arange(-6, 6.01, 0.25).astype(md.float4_e2m1fn)}))
to_fp4 = lambda x: FP4[np.abs(x[..., None] - FP4).argmin(-1)]
e4m3 = lambda s: s.astype(md.float8_e4m3fn).astype(np.float64)

def nvfp4_blocks(x, search):
    xb = x.reshape(-1, 16); amax = np.abs(xb).max(1, keepdims=True)
    ratios = np.linspace(0.6, 1.0, 41) if search else np.array([1.0])
    best_err, best_q = np.full(amax.shape, np.inf), np.zeros_like(xb)
    for r in ratios:                       # candidate block scales (FP8-rounded), keep the best per block
        s = np.maximum(e4m3(amax * r / 6), 1e-12)
        q = to_fp4(np.clip(xb / s, -6, 6)) * s
        err = ((xb - q) ** 2).sum(1, keepdims=True)
        better = err < best_err; best_err = np.where(better, err, best_err); best_q = np.where(better, q, best_q)
    return best_q.reshape(x.shape)

sq = lambda a, b: 10 * np.log10((a ** 2).sum() / ((a - b) ** 2).sum())
w = rng.standard_t(df=4, size=1 << 18) * 0.02            # heavy-ish tailed weights
x = w / (np.abs(w).max() / (6 * 448))                  # apply NVFP4's per-tensor FP32 scale first
print(f"NVFP4, scale = block amax : {sq(x, nvfp4_blocks(x, False)):.2f} dB")
print(f"NVFP4, MSE-searched scale : {sq(x, nvfp4_blocks(x, True)):.2f} dB")
```

```text
NVFP4, scale = block amax : 20.71 dB
NVFP4, MSE-searched scale : 21.18 dB
```

<details class="walk" id="walk-mse" data-walk="calib/mse"><summary>MSE grid search: try many clips, keep the best</summary></details>

## ACIQ: the analytical clip

{% include spec.html id="aciq" %}

ACIQ (Banner, Nahshan & Soudry, 2019) replaces the search with algebra. Assume the tensor is Laplace with scale $b$ (or Gaussian with $\sigma$). For a symmetric clip $\alpha$ and $M$ bits the expected error is

$$E(\alpha) \;=\; \underbrace{2b^2 e^{-\alpha/b}}_{\text{clipping}} \;+\; \underbrace{\frac{\alpha^2}{3\cdot 4^{M}}}_{\text{rounding}},$$

whose minimum is a fixed multiple of $b$ for each $M$. Estimate $b = \operatorname{mean}\vert x - \mu\vert$ from the calibration data and you have the clip — no histogram, no search.

```python
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erfc

laplace = lambda a, M: 2 * np.exp(-a) + a ** 2 / (3 * 4 ** M)                          # b = 1
gauss = lambda a, M: (a**2 + 1) * erfc(a / np.sqrt(2)) - a * np.sqrt(2 / np.pi) * np.exp(-a**2 / 2) + a**2 / (3 * 4**M)
print("bits  alpha*/b (Laplace)  alpha*/sigma (Gaussian)")
for M in range(2, 9):
    aL = minimize_scalar(lambda a: laplace(a, M), bounds=(0.1, 30), method="bounded").x
    aG = minimize_scalar(lambda a: gauss(a, M), bounds=(0.1, 12), method="bounded").x
    print(f"{M:4d}  {aL:17.2f}  {aG:22.2f}")
```

```text
bits  alpha*/b (Laplace)  alpha*/sigma (Gaussian)
   2               2.83                    1.71
   3               3.90                    2.15
   4               5.03                    2.56
   5               6.20                    2.94
   6               7.41                    3.29
   7               8.65                    3.62
   8               9.90                    3.92
```

These reproduce the constants in the ACIQ paper (2.83 b, 3.89 b, 5.03 b … for Laplace; 1.71 σ, 2.15 σ, 2.55 σ … for Gaussian). ACIQ’s value today is less the method than the lesson: the optimal clip is a property of the distribution’s shape and the bit-width, and you can reason about it before you run anything. Its weakness is the prior — use the Laplace constants on Gaussian data at 8 bits and you clip too wide (try it in the bench above).

<details class="walk" id="walk-aciq" data-walk="calib/aciq"><summary>ACIQ: the best clip from a formula</summary></details>

## Learned ranges

Two methods make the range itself a trainable parameter: **PACT** learns the ceiling of a clipped ReLU, and **LSQ / LSQ+** learn the step size (and offset) by gradient descent through the rounding. Both need training and are covered with QAT in Chapter 10; **AdaScale** and **OmniQuant’s learnable weight clipping** do the same block by block on calibration data (Chapters 6 and 8).

## Outlier-aware clipping and decomposition

{% include spec.html id="oclip" %}

Sometimes the tail is not noise. Above roughly 6.7 B parameters, transformer activations develop a handful of **outlier feature dimensions** — the same few channels, in most layers and most tokens, with magnitudes 20–100× the rest (Dettmers et al., 2022). Clipping them destroys the model; covering them destroys everyone else’s resolution. **LLM.int8()** splits the matmul: columns of $X$ whose magnitude exceeds a threshold (6.0) are multiplied in FP16 with the matching rows of $W$; everything else in INT8 with per-token × per-channel scales.

```python
import numpy as np
rng = np.random.default_rng(4)
T, K, N = 64, 1024, 256
X = rng.standard_normal((T, K)); W = rng.standard_normal((K, N)) * 0.05
out_ch = rng.choice(K, 6, replace=False); X[:, out_ch] *= 40           # systematic outlier features

def q8_rows(A):                                                          # absmax per row (token / output)
    s = np.abs(A).max(1, keepdims=True) / 127; return np.round(A / s).clip(-127, 127) * s

def int8_matmul(X, W):   return q8_rows(X) @ q8_rows(W.T).T
def llm_int8(X, W, thr=6.0):
    o = (np.abs(X) > thr).any(0)                                         # columns holding outliers
    return X[:, o] @ W[o] + int8_matmul(X[:, ~o], W[~o])

Y = X @ W; rel = lambda A: np.linalg.norm(A - Y) / np.linalg.norm(Y)
print(f"plain INT8 (per-token x per-channel): relative error {rel(int8_matmul(X, W)):.4f}")
print(f"LLM.int8() decomposition            : relative error {rel(llm_int8(X, W)):.4f}"
      f"  ({(np.abs(X) > 6).any(0).sum()} of {K} columns in FP16)")
```

```text
plain INT8 (per-token x per-channel): relative error 0.0504
LLM.int8() decomposition            : relative error 0.0033  (6 of 1024 columns in FP16)
```

The decomposition is lossless in practice but slow: the FP16 path, the gather and the scatter cost more than INT8 saves at small batch. Its lasting contribution is diagnostic — it named the outlier-feature problem that SmoothQuant, rotations and block-scaled formats (Chapter 8) then solved without a second datapath.

<details class="walk" id="walk-oclip" data-walk="calib/oclip"><summary>Outlier decomposition: a dense small part and a sparse exact part</summary></details>

## Outlier channel splitting

{% include spec.html id="ocs" %}

OCS (Zhao et al., 2019) removes outliers by **duplication**: for a weight $w$ that sets the range, replace the neuron (or input channel) it belongs to with two copies carrying $w/2$ each, and duplicate the matching input (or output) so the layer computes the same function. The tensor’s maximum halves; the cost is one more channel per split.

<figure class="algo">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Outlier channel splitting (weights)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>layer y = W x (W: out × in), expand ratio r (e.g. 0.02)</div>
<ol class="algo-lines">
<li data-note="Budget: how many extra input channels we can afford (a few percent more MACs).">k ← ⌈r · in⌉</li>
<li data-note="Repeat k times so that a channel can be split more than once if it still holds the maximum.">repeat k times:</li>
<li class="i1" data-note="Find the input channel j holding the largest |weight| in the whole tensor — it sets the per-tensor range.">j ← argmax_col max |W[:, j]|</li>
<li class="i1" data-note="Halve column j and append a copy: W[:, j] x_j = (W[:, j]/2) x_j + (W[:, j]/2) x_j.">W[:, j] ← W[:, j] / 2 ;  W ← [W, W[:, j]]</li>
<li class="i1" data-note="The producer of x (previous layer, or the input) must emit x_j twice — duplicate its output row.">duplicate input channel j in the producer</li>
<li data-note="Range is now set by the next-largest column; quantize with any calibrator.">quantize W with the reduced range</li>
</ol>
<div class="algo-sig"><b>out</b>a functionally identical layer with in + k inputs and a smaller max|W|</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

```python
import numpy as np
rng = np.random.default_rng(5)
W = rng.standard_normal((64, 128)) * 0.1; W[3, 17] = 2.0; W[40, 99] = -1.5     # two outlier weights
x = rng.standard_normal(128)

def ocs(W, x, k):
    W, x = W.copy(), x.copy()
    for _ in range(k):
        j = np.abs(W).max(0).argmax()
        W[:, j] /= 2; W = np.hstack([W, W[:, j:j + 1]]); x = np.append(x, x[j])
    return W, x

def q4(W): s = np.abs(W).max() / 7; return np.round(W / s).clip(-7, 7) * s
W2, x2 = ocs(W, x, 4)
print("same function:", np.allclose(W @ x, W2 @ x2), "| max|W|:", np.abs(W).max(), "->", np.abs(W2).max().round(3))
print(f"INT4 per-tensor output error: before {np.linalg.norm(W@x - q4(W)@x):.3f}, after OCS {np.linalg.norm(W2@x2 - q4(W2)@x2):.3f}")
```

```text
same function: True | max|W|: 2.0 -> 0.75
INT4 per-tensor output error: before 7.453, after OCS 2.872
```

<details class="walk" id="walk-ocs" data-walk="calib/ocs"><summary>Outlier channel splitting: halve the outlier, use it twice</summary></details>

## Calibration data and practice

- **How much.** 128–512 samples is the common default for LLM PTQ (e.g. 512 × 2048 tokens), 500–1000 images for CNNs. More rarely hurts; the returns flatten quickly for range estimation, less quickly for reconstruction methods (Chapters 6–7).
- **Which.** Match the deployment distribution: a code model calibrated on Wikipedia text underestimates the ranges of code tokens. For instruction-tuned and reasoning models, calibrate on chat-formatted, model-generated text — the activations differ.
- **Per-tensor vs per-channel statistics.** Collect at the granularity you will quantize at. Per-channel activation statistics are what SmoothQuant and AWQ consume.
- **Batch effects.** Observers see padded positions unless you mask them; padding zeros and attention-sink tokens skew min–max and percentiles.
- **Dynamic beats static** for LLM activations whenever the hardware allows it (Chapter 3).

| Method | Needs | Optimises | Best for | Weak when |
|---|---|---|---|---|
| Min–max | one pass | coverage | weights at 8 bits | outliers, low bits |
| EMA min–max | many batches | smoothed coverage | QAT observers | early, shifting ranges |
| Percentile | histogram | tail mass | CNN/ViT activations | knob depends on bits |
| KL / entropy | histogram | distribution shape | classification CNNs, INT8 | LLM activations (over-clips) |
| MSE search | data (or none, for weights) | squared error | 4-bit weights, FP4 block scales | objective ≠ task loss |
| ACIQ | two statistics | expected error under a prior | quick 4-bit estimates | prior mismatch |
| LLM.int8() | threshold | keeps outliers exact | > 6.7 B LLMs, INT8 | latency |
| OCS | graph rewrite | smaller range | fixed-function per-tensor hardware | many outliers |

<div class="callout ponder"><span class="ct">Open question</span>
<p>Every calibrator here minimises a per-tensor proxy (MSE, KL, coverage). The network cares about the end-task loss, which weighs channels and tokens very differently. Sensitivity-weighted calibration (Fisher-weighted MSE, output-MSE as in Sequential MSE) closes part of the gap — how much of PTQ’s remaining loss is just the wrong objective?</p>
</div>

## Key Takeaways

- Clipping and rounding error trade off in a U-curve whose minimum depends on bits and tail weight.
- Min–max is right for 8-bit weights; EMA min–max is the QAT observer; percentile and KL suit CNN activations.
- MSE grid search is the workhorse for 4-bit weights and NVFP4/MXFP4 block scales.
- ACIQ gives the optimal clip in closed form under a Laplace or Gaussian prior: 5.03 b at 4 bits for Laplace.
- Systematic outlier features need a different path (LLM.int8()), a rescale (Chapter 8), or splitting (OCS) — not a better clip.

## Check Yourself

<details class="check"><summary>Why does the best clip ratio c/σ grow with the bit-width?</summary>
<p>Rounding error $\propto (c/2^b)^2$ shrinks by 4× per bit while clipping error depends only on c. With more bits you can afford a wider range before rounding error dominates, so the optimum moves outward toward the true maximum.</p></details>
<details class="check"><summary>In entropy calibration, why is the clipped tail added to P but not to Q?</summary>
<p>P is the reference: clipping maps tail values onto the threshold, so their mass belongs in the last bin. Q describes what the quantized grid represents from the in-range data; leaving the tail out makes the divergence grow when a large share of mass is clipped, penalising thresholds that are too small.</p></details>
<details class="check"><summary>A tensor’s mean absolute deviation is 0.08. What clip does ACIQ suggest at 4 bits, assuming Laplace?</summary>
<p>For Laplace, b = mean|x − μ| = 0.08, so α* ≈ 5.03 × 0.08 ≈ 0.40.</p></details>
<details class="check"><summary>Why is LLM.int8() accurate but slow at batch 1?</summary>
<p>It keeps a separate FP16 matmul for the outlier columns plus gather/scatter of those columns, and INT8 kernels with per-token dequantization. At batch 1 the work is tiny and memory-bound, so the extra kernels and data movement outweigh INT8’s savings.</p></details>
<details class="check"><summary>What does outlier channel splitting cost, and when is it worth it?</summary>
<p>One extra channel (and its MACs and storage) per split, plus a modified producer. Worth it on hardware that only supports per-tensor scales, when a few channels hold the outliers and a few percent more MACs buy a 2× smaller range.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| 8-bit Inference with TensorRT | Migacz (NVIDIA), GTC 2017 | [slides](https://on-demand.gputechconf.com/gtc/2017/presentation/s7310-8-bit-inference-with-tensorrt.pdf) | Entropy calibrator |
| Integer Quantization for Deep Learning Inference | Wu et al., 2020 | [arXiv:2004.09602](https://arxiv.org/abs/2004.09602) | Max / entropy / percentile / MSE comparison |
| Post-training 4-bit quantization of convolutional networks (ACIQ) | Banner, Nahshan & Soudry, NeurIPS 2019 | [arXiv:1810.05723](https://arxiv.org/abs/1810.05723) | Analytical clipping |
| Low-bit Quantization of Neural Networks for Efficient Inference (OMSE) | Choukroun et al., 2019 | [arXiv:1902.06822](https://arxiv.org/abs/1902.06822) | MSE-optimal ranges |
| LLM.int8() | Dettmers et al., NeurIPS 2022 | [arXiv:2208.07339](https://arxiv.org/abs/2208.07339) | Outlier features, mixed decomposition |
| Improving Neural Network Quantization without Retraining using Outlier Channel Splitting | Zhao et al., ICML 2019 | [arXiv:1901.09504](https://arxiv.org/abs/1901.09504) | OCS |
| Quantizing deep convolutional networks for efficient inference | Krishnamoorthi, 2018 | [arXiv:1806.08342](https://arxiv.org/abs/1806.08342) | EMA observers in QAT |

---

**Next:** [Chapter 5 — Arbitrary Bit-Width Quantization](05_arbitrary_bitwidth.md) — why 3, 5 and 6 bits are often the right answer, and how to store and compute with widths the hardware does not name.

[← Back to Contents](./README.md)
