---
title: "Classic PTQ: Equalize, Correct, Round"
description: "The post-training toolbox that made per-tensor INT8 and then 4-bit CNNs work without retraining: cross-layer equalization, bias correction, BatchNorm re-estimation, data-free quantization (DFQ, ZeroQ), AdaRound, BRECQ, QDrop, Sequential MSE and AdaScale — with runnable PyTorch."
techniques: [cle, bc, bnre, dfq, adaround, brecq, qdrop, seqmse, adascale, adaquant, obq, vitptq, zsq]
related:
  - { id: vision, why: "The CNN and ViT architectures these methods were developed on." }
  - { id: weight-analysis, why: "Per-channel weight ranges — the diagnostic that tells you CLE is needed." }
---

[← Back to Contents](./README.md)

# Classic PTQ: Equalize, Correct, Round

> **The one-sentence version:** Before you calibrate, make the tensors easy to quantize (equalize ranges across channels); after you quantize, fix the systematic errors (bias correction, BN re-estimation); and instead of rounding each weight to nearest, choose the rounding that minimises the layer’s or block’s *output* error.

The methods in this chapter were developed between 2019 and 2022 for convolutional networks bound for phones, cameras and cars — hardware that often supports only per-tensor INT8. They remain the backbone of every edge PTQ toolkit (AIMET, NNCF, Brevitas, MQBench) and their ideas reappear, scaled up, in the LLM methods of the next two chapters: AWQ is equalization against activations, GPTQ is learned rounding with a Hessian, OmniQuant is AdaRound plus SmoothQuant made learnable.

## Why per-tensor INT8 broke MobileNet

Depthwise-separable networks (MobileNetV2, EfficientNet) have convolutions whose output channels differ in range by two or three orders of magnitude after BatchNorm folding. With one scale per tensor, the widest channel sets the grid and the narrow channels round to zero. Nagel et al. (2019) reported MobileNetV2 dropping to near-chance top-1 under per-tensor INT8 weight quantization — and recovering to within about a point of FP32 with the two fixes below, *without any data*.

<aside class="side"><span class="sk">diagnose first</span>Plot the per-output-channel min/max of every folded weight. A spread above ~10× between channels is the signature of a layer that needs CLE (or per-channel scales).</aside>

<div class="lab" data-lab="cle" id="lab-cle"><noscript>Interactive lab: Cross-layer equalization on eight uneven channels: watch the weakest channel win back its steps of the INT8 grid.</noscript></div>

## Cross-layer equalization

{% include spec.html id="cle" %}

ReLU (and any piecewise-linear activation through the origin) is **positively homogeneous**: $\operatorname{ReLU}(s\,x) = s\operatorname{ReLU}(x)$ for $s > 0$. So for two consecutive layers $y = W_2\,\operatorname{ReLU}(W_1 x + b_1)$ we can scale output channel $i$ of layer 1 down by $s_i$ and input channel $i$ of layer 2 up by $s_i$ without changing the function:

$$W_1 \leftarrow S^{-1} W_1,\quad b_1 \leftarrow S^{-1} b_1,\quad W_2 \leftarrow W_2 S,\qquad S = \operatorname{diag}(s).$$

Choosing $s_i = \sqrt{r^{(1)}_i / r^{(2)}_i}$, where $r^{(1)}_i$ is the range of output channel $i$ of $W_1$ and $r^{(2)}_i$ the range of input channel $i$ of $W_2$, makes both ranges equal to $\sqrt{r^{(1)}_i r^{(2)}_i}$ — the choice that maximises the total precision of the pair.

<figure class="algo" data-fig="cle" data-intro="Cross-layer equalization for a pair of layers separated by a ReLU. No data needed; apply after BatchNorm folding, iterate over all pairs until ranges stop changing.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Cross-layer equalization (one pair)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>folded W₁ (C×…), b₁, W₂ (…×C×…), with a positively homogeneous activation between them</div>
<ol class="algo-lines">
<li data-s="0" data-note="Start from the BN-folded weights: the ranges that matter are those the NPU will see.">fold BatchNorm into W₁, b₁ <i>▷ Chapter 18</i></li>
<li data-s="1" data-note="Per-channel ranges: max |W₁| over each OUTPUT channel of layer 1, and max |W₂| over each INPUT channel of layer 2 — the same channel index i.">r₁ᵢ ← max |W₁[i, …]| ;  r₂ᵢ ← max |W₂[:, i, …]|</li>
<li data-s="2" data-note="The geometric-mean scale makes the two ranges equal after rescaling.">sᵢ ← √(r₁ᵢ / r₂ᵢ)</li>
<li data-s="2" data-note="Rescale. The bias must be scaled with its output channel or the ReLU threshold moves.">W₁[i] ← W₁[i] / sᵢ ;  b₁[i] ← b₁[i] / sᵢ ;  W₂[:, i] ← sᵢ · W₂[:, i]</li>
<li data-s="3" data-note="Both layers now have per-channel ranges √(r₁ᵢ r₂ᵢ): far more uniform, so a single per-tensor scale wastes far less.">⇒ ranges on both sides ← √(r₁ᵢ r₂ᵢ)</li>
<li data-s="3" data-note="In a chain, equalising pair (1,2) changes layer 2’s output ranges, which pair (2,3) uses. Sweep until convergence (a few iterations).">repeat over all consecutive pairs until converged</li>
</ol>
<div class="algo-sig"><b>out</b>a functionally identical network with equalised per-channel ranges</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import numpy as np
rng = np.random.default_rng(0)
C_in, C, C_out = 32, 48, 32
W1 = rng.standard_normal((C, C_in)) * np.exp(rng.uniform(-3, 1.5, (C, 1)))   # channel ranges span ~100x
b1 = rng.standard_normal(C) * 0.1
W2 = rng.standard_normal((C_out, C)) * 0.2
relu = lambda z: np.maximum(z, 0)
f = lambda W1, b1, W2, x: W2 @ relu(W1 @ x + b1[:, None])

r1, r2 = np.abs(W1).max(1), np.abs(W2).max(0)
s = np.sqrt(r1 / r2)
W1e, b1e, W2e = W1 / s[:, None], b1 / s, W2 * s[None, :]

x = rng.standard_normal((C_in, 512))
print("function unchanged:", np.allclose(f(W1, b1, W2, x), f(W1e, b1e, W2e, x)))
print(f"layer-1 channel range spread (max/min): {r1.max()/r1.min():8.1f} -> {np.abs(W1e).max(1).max()/np.abs(W1e).max(1).min():6.1f}")

def q8_tensor(W): s = np.abs(W).max() / 127; return np.round(W / s).clip(-127, 127) * s
def out_err(W1, b1, W2):
    y, yq = f(W1, b1, W2, x), f(q8_tensor(W1), b1, q8_tensor(W2), x)
    return 10 * np.log10((y ** 2).sum() / ((y - yq) ** 2).sum())
print(f"per-tensor INT8 output SQNR: before CLE {out_err(W1, b1, W2):5.1f} dB, after CLE {out_err(W1e, b1e, W2e):5.1f} dB")
```

```text
function unchanged: True
layer-1 channel range spread (max/min):    110.1 ->   10.0
per-tensor INT8 output SQNR: before CLE  35.2 dB, after CLE  39.3 dB
```

CLE has limits worth knowing. It needs a positively homogeneous activation (ReLU, ReLU6 only within its linear region, LeakyReLU, PReLU with care; **not** SiLU, GELU or Swish), it can push activation ranges *up* (the scales move into the activations between the layers), and it interacts with ReLU6’s clip at 6 — AIMET replaces ReLU6 with ReLU before equalizing.

<details class="walk" id="walk-cle" data-walk="ptq/cle"><summary>Cross-layer equalization: move range from one layer to the next</summary></details>

## Bias correction

{% include spec.html id="bc" %}

Rounding errors are not zero-mean per output channel. With $\varepsilon = W_q - W$, the layer output shifts by $\mathbb{E}[\varepsilon\, x] = \varepsilon\,\mathbb{E}[x]$, and when inputs are post-ReLU ($\mathbb{E}[x] > 0$) that shift is systematic. Subtract it from the bias. **Empirical** bias correction measures $\mathbb{E}[x]$ on calibration data; **analytical** bias correction (the data-free version) computes it from the preceding BatchNorm’s $\beta$ and $\gamma$ assuming a clipped Gaussian.

```python
import numpy as np
rng = np.random.default_rng(1)
W = rng.standard_normal((64, 256)) * 0.05; b = np.zeros(64)
X = np.maximum(rng.standard_normal((256, 2000)) + 0.5, 0)                 # post-ReLU inputs, E[x] > 0

def q4_tensor(W): s = np.abs(W).max() / 7; return np.round(W / s).clip(-7, 7) * s
Wq = q4_tensor(W)
Y, Yq = W @ X + b[:, None], Wq @ X + b[:, None]
bias_shift = (Wq - W) @ X.mean(1)                                         # E[eps x] = eps E[x]
Yc = Yq - bias_shift[:, None]
print(f"mean output shift per channel   : before {np.abs((Yq - Y).mean(1)).mean():.4f}, after {np.abs((Yc - Y).mean(1)).mean():.2e}")
print(f"output MSE                      : before {((Yq - Y) ** 2).mean():.5f}, after {((Yc - Y) ** 2).mean():.5f}")
```

```text
mean output shift per channel   : before 0.0708, after 2.32e-17
output MSE                      : before 0.01749, after 0.00928
```

<details class="walk" id="walk-bc" data-walk="ptq/bc"><summary>Bias correction: remove the average shift that rounding leaves</summary></details>

## BatchNorm re-estimation

{% include spec.html id="bnre" %}

Any change to the weights — quantization, pruning, QAT — changes the statistics of the activations that BatchNorm normalises. The stored running mean and variance describe the *old* network. Re-estimating them is a few hundred forward passes in training mode with no gradient, and it routinely recovers points of accuracy after aggressive QAT or channel pruning, before the BN is finally folded.

```python
import torch, torch.nn as nn
torch.manual_seed(0)
conv, bn = nn.Conv2d(16, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32)
data = [torch.randn(32, 16, 16, 16) for _ in range(20)]

def estimate(model):                                # cumulative running statistics, no gradients
    bn.reset_running_stats(); bn.momentum = None; model.train()
    with torch.no_grad():
        for x in data: model(x)
    model.eval()

model = nn.Sequential(conv, bn); estimate(model)
with torch.no_grad(): y_fp = model(data[0])

with torch.no_grad():                               # quantize the conv to 2 bits (ternary), per tensor
    w = conv.weight; s = w.abs().max() / 2; conv.weight.copy_((w / s).round().clamp(-1, 1) * s)
    y_stale = model(data[0])
estimate(model)
with torch.no_grad(): y_new = model(data[0])
std = lambda y: y.std(dim=(0, 2, 3)).mean().item()                # BN output should be ~unit variance
mean = lambda y: y.mean(dim=(0, 2, 3)).abs().mean().item()
print(f"FP model         : BN output mean |mu| {mean(y_fp):.3f}, std {std(y_fp):.3f}")
print(f"stale statistics : BN output mean |mu| {mean(y_stale):.3f}, std {std(y_stale):.3f}")
print(f"re-estimated     : BN output mean |mu| {mean(y_new):.3f}, std {std(y_new):.3f}")
```

```text
FP model         : BN output mean |mu| 0.012, std 1.000
stale statistics : BN output mean |mu| 0.008, std 0.752
re-estimated     : BN output mean |mu| 0.011, std 1.002
```

<details class="walk" id="walk-bnre" data-walk="ptq/bnre"><summary>BatchNorm re-estimation: measure the statistics again</summary></details>

## Data-free quantization: DFQ and ZeroQ

{% include spec.html id="dfq" %}

**DFQ** (Nagel et al., 2019) is the pipeline above with no data at all: fold BN → CLE → absorb high biases into the next layer → analytical bias correction from BN statistics → per-tensor INT8. **ZeroQ** (Cai et al., 2020) goes further and *synthesises* calibration data: start from random noise and optimise the input so that the batch statistics at every BatchNorm layer match that layer’s stored running mean and variance. The result — “distilled data” — is not natural-looking, but it exercises the network like real data does, which is all calibration (and even sensitivity analysis for mixed precision) needs.

<figure class="algo" data-intro="ZeroQ distils calibration inputs from the BatchNorm statistics stored in the trained network itself.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">ZeroQ: distilled calibration data</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>trained network with BN layers ℓ = 1…L storing (μ_ℓ, σ_ℓ²); batch size B; steps T</div>
<ol class="algo-lines">
<li data-note="Random Gaussian images of the input shape are the starting point.">x ← 𝒩(0, I) of shape (B, 3, H, W)</li>
<li data-note="Gradient descent on the input, not the weights.">for t ← 1 … T:</li>
<li class="i1" data-note="Forward pass; at each BN layer record the mean and variance of its input over the batch.">forward x; collect (μ̃_ℓ, σ̃_ℓ²) at every BN input</li>
<li class="i1" data-note="Statistics-matching loss: the synthetic batch should look, to every BN layer, like the training data did.">ℒ ← Σ_ℓ ‖μ̃_ℓ − μ_ℓ‖² + ‖σ̃_ℓ − σ_ℓ‖²</li>
<li class="i1" data-note="Update the inputs.">x ← x − η ∇ₓℒ</li>
<li data-note="Use x for range calibration and for per-layer sensitivity (ZeroQ also uses it to pick mixed precision).">calibrate quantizers on x</li>
</ol>
<div class="algo-sig"><b>out</b>distilled data x for calibration — no training samples touched</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

<details class="walk" id="walk-dfq" data-walk="ptq/dfq"><summary>Data-free ranges: read them from BatchNorm</summary></details>

### When synthetic images are not enough: a generator

{% include spec.html id="zsq" %}

ZeroQ optimises a batch of images directly. That is enough to calibrate INT8 ranges, but reconstruction at 4 bits and below needs more varied inputs. **GDFQ** (Xu et al., 2020) trains a small generator whose images match the stored BatchNorm statistics *and* are classified as a requested class. **GENIE** (Jeon et al., 2023) optimises the generator’s latent codes together with the generator, then runs a block reconstruction on the result. With these, data-free results come close to those obtained with real calibration images at W4A4 (reported).

One limit is worth knowing before you plan around it: the trick depends on stored BatchNorm statistics. A vision transformer or ConvNeXt has LayerNorm, stores none, and needs either real images or a method designed for it.

<details class="walk" id="walk-zsq" data-walk="ptq/zsq"><summary>Zero-shot data: make an input that BatchNorm believes in</summary></details>

## AdaRound: learning to round

{% include spec.html id="adaround" %}

Round-to-nearest minimises each weight’s *own* error, but the network cares about the layer’s *output*. Nagel et al. (2020) showed that the second-order expansion of the task loss around the FP weights reduces, under mild assumptions, to the layer reconstruction error $\Vert WX - \tilde W X\Vert_F^2$, and that the best rounding of each weight — down or up — is a binary optimisation that round-to-nearest solves badly. AdaRound relaxes it: each weight gets a continuous variable $V$, the soft-quantized weight is

$$\tilde W = s\cdot\operatorname{clip}\!\Big(\big\lfloor W/s \big\rfloor + h(V),\ q_{\min},\ q_{\max}\Big),\qquad h(V) = \operatorname{clip}\big(\sigma(V)(\zeta - \gamma) + \gamma,\, 0,\, 1\big),$$

with $\zeta = 1.1, \gamma = -0.1$ (a *rectified* sigmoid that can reach exactly 0 and 1), and a regulariser that anneals $h$ toward 0 or 1.

<figure class="algo" data-fig="adaround" data-intro="AdaRound for one layer. The scale s is fixed beforehand (min–max or MSE); only the up/down decisions are learned.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">AdaRound (one layer)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>W, scale s, calibration inputs X (from the already-quantized upstream), λ, β schedule 20 → 2</div>
<ol class="algo-lines">
<li data-s="0" data-note="Baseline: round-to-nearest decides every weight independently by its fractional part.">RTN: W̃ ← s · round(W / s)</li>
<li data-s="1" data-note="Initialise V so that h(V) equals the fractional part of W/s: the soft weight starts exactly at W.">V ← h⁻¹(W/s − ⌊W/s⌋)</li>
<li data-s="2" data-note="Optimise V with Adam on the output reconstruction error plus a regulariser that is 0 only when h ∈ {0, 1}.">minimise ‖WX − W̃(V)X‖² + λ Σ (1 − |2h(V) − 1|^β)</li>
<li data-s="3" data-note="Anneal β from 20 to 2 after a warm-up: early on the regulariser is flat and V moves freely; late it is sharp and pushes every h to an end point.">anneal β : 20 → 2 (after 20 % warm-up)</li>
<li data-s="4" data-note="Harden: the learned decision. Some weights now round the ‘wrong’ way — and the layer output is better for it.">W̃ ← s · clip(⌊W/s⌋ + 𝟙[h(V) ≥ ½])</li>
</ol>
<div class="algo-sig"><b>out</b>quantized W̃ on the same grid as RTN, with better rounding</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import torch
torch.manual_seed(0)
d_in, d_out, n, bits = 128, 64, 1024, 3
W = torch.randn(d_out, d_in) * 0.1
rank = 32                                                     # activations live near a low-dim subspace
X = (torch.randn(n, rank) @ torch.randn(rank, d_in) / rank ** 0.5 + 0.2 * torch.randn(n, d_in)).relu()
qmax = 2 ** (bits - 1) - 1
s = W.abs().amax(1, keepdim=True) / qmax                      # per-channel scale, fixed

def quant(floor_plus):
    return s * floor_plus.clamp(-qmax - 1, qmax)

err = lambda Wq: ((X @ W.T - X @ Wq.T) ** 2).mean().item()
W_rtn = quant(torch.round(W / s))

zeta, gamma = 1.1, -0.1
rest = W / s - torch.floor(W / s)
V = torch.log((rest - gamma) / (zeta - rest)).clone().requires_grad_(True)   # h(V) = rest at init
h = lambda V: (torch.sigmoid(V) * (zeta - gamma) + gamma).clamp(0, 1)
opt, steps, lam = torch.optim.Adam([V], lr=1e-2), 2000, 0.1
for t in range(steps):
    beta = 20 - (20 - 2) * max(0, t - 0.2 * steps) / (0.8 * steps)
    Wsoft = quant(torch.floor(W / s) + h(V))
    rec = ((X @ W.T - X @ Wsoft.T) ** 2).mean()
    reg = (1 - (2 * h(V) - 1).abs().pow(beta)).sum() if t > 0.2 * steps else torch.tensor(0.)
    opt.zero_grad(); (rec + lam * reg / W.numel()).backward(); opt.step()
W_ada = quant(torch.floor(W / s) + (h(V) >= 0.5).float())
flipped = ((W_ada != W_rtn).float().mean() * 100).item()
print(f"{bits}-bit output MSE: RTN {err(W_rtn):.3e} | AdaRound {err(W_ada):.3e} ({err(W_rtn)/err(W_ada):.2f}x better), "
      f"{flipped:.1f} % of weights round the other way")
```

```text
3-bit output MSE: RTN 5.616e-02 | AdaRound 1.552e-02 (3.62x better), 11.6 % of weights round the other way
```

<div class="callout practice"><span class="ct">In practice</span>
<p>Run AdaRound layer by layer in network order, feeding each layer the outputs of the <em>already-quantized</em> upstream so it corrects accumulated error. 10 000 iterations per layer on ~1 000 images is the paper’s setting; AIMET defaults are similar. AdaRound composes with CLE and bias correction (do them first) and is pointless before QAT — QAT re-learns the weights and overwrites the rounding.</p>
</div>

<details class="walk" id="walk-adaround" data-walk="ptq/adaround"><summary>AdaRound: learn which weights to round up</summary></details>

### AdaQuant: let the weights move too

{% include spec.html id="adaquant" %}

AdaRound allows each weight two values: the grid point below it and the one above. **AdaQuant** (Hubara et al., 2021) drops that restriction. It optimises a continuous correction $V$ to the weights, together with the scales, through a straight-through quantizer:

$$\min_{V,\,s_w,\,s_x}\ \big\| W X - Q_{s_w}(W + V)\, Q_{s_x}(X) \big\|_F^2 .$$

More freedom gives a lower calibration error, and also more room to overfit. The authors’ rule of thumb is to use AdaQuant when you have more samples than unknowns per output, and to fall back to scale-only tuning for layers with fewer. The paper added two pieces that became standard: an **integer program** that assigns bits per layer from measured losses, and BatchNorm re-tuning at the end.

<details class="walk" id="walk-adaquant" data-walk="ptq/adaquant"><summary>AdaQuant: let the weights move as well</summary></details>

## Optimal Brain Quantization: the Hessian route

{% include spec.html id="obq" %}

AdaRound finds good roundings by gradient descent. There is a direct way too, and it is where GPTQ comes from. For one output row $w$ with inputs $X$, the layer error is an exact quadratic with Hessian $H = 2XX^\top$. If weight $p$ is forced to its grid value, the best response of all the others is known in closed form:

$$\delta w = -\frac{w_p - q_p}{[H^{-1}]_{pp}}\, H^{-1}_{:,p}, \qquad \text{error increase} = \frac{(w_p - q_p)^2}{2\,[H^{-1}]_{pp}} .$$

**Optimal Brain Quantization** (Frantar & Alistarh, 2022) applies this one weight at a time, always choosing the weight that is cheapest to fix next, and updates $H^{-1}$ after each step. The authors evaluated it on ResNets, YOLOv5 and BERT. A convolution becomes a linear layer once its input is unfolded into patches, which is worked out in [Chapter 7](07_llm_weight_only.md#gptq-on-convolutions).

```python
import numpy as np
rng = np.random.default_rng(0)
d_out, d_in, n = 64, 72, 2048                                    # e.g. a 3x3 conv with 8 input channels: 8 * 9 = 72 inputs per output
L = rng.standard_normal((d_in, 12)); X = np.maximum(L @ rng.standard_normal((12, n)) * .4 + .5 * rng.standard_normal((d_in, n)), 0)   # correlated, post-ReLU
W = rng.standard_normal((d_out, d_in)) * 0.05
bits = 3; s = np.abs(W).max(1) / (2 ** (bits - 1) - 1)           # one scale per output channel
q = lambda v, sc: np.clip(np.round(v / sc), -2 ** (bits - 1), 2 ** (bits - 1) - 1) * sc
H = 2 * X @ X.T / n; H += .01 * np.mean(np.diag(H)) * np.eye(d_in); Hi0 = np.linalg.inv(H)

def brain(order):                                                 # order: "greedy" (OBQ) or "fixed" (GPTQ)
    Q = np.zeros_like(W)
    for r in range(d_out):
        w, Hi, left = W[r].copy(), Hi0.copy(), np.ones(d_in, bool)
        for step in range(d_in):
            if order == "greedy":
                cost = (w - q(w, s[r])) ** 2 / np.diag(Hi).clip(1e-12); cost[~left] = np.inf; p = int(cost.argmin())
            else: p = step
            v = q(w[p], s[r]); w -= (w[p] - v) / Hi[p, p] * Hi[:, p]; w[p] = Q[r, p] = v; left[p] = False
            Hi -= np.outer(Hi[:, p], Hi[p]) / Hi[p, p]; Hi[p] = Hi[:, p] = 0; Hi[p, p] = 1e-12
    return Q
err = lambda Q: np.linalg.norm((W - Q) @ X) ** 2 / np.linalg.norm(W @ X) ** 2
print(f"W{bits} output error: nearest {err(q(W, s[:, None])):.4f} | fixed order (GPTQ) {err(brain('fixed')):.4f} | greedy order (OBQ) {err(brain('greedy')):.4f}")
```

```text
W3 output error: nearest 0.0764 | fixed order (GPTQ) 0.0261 | greedy order (OBQ) 0.0241
```

The greedy order costs one inverse Hessian *per output row*. That is fine for a CNN with a few hundred rows and far too much for an LLM. GPTQ noticed that a fixed order loses little, and lets all rows share a single factorisation.

<details class="walk" id="walk-obq" data-walk="ptq/obq"><summary>Optimal Brain Quantizer: fix the cheapest weight, repair the rest, repeat</summary></details>

## BRECQ and QDrop: reconstruct blocks, not layers

{% include spec.html id="brecq" %}

Layer-wise reconstruction ignores that an error in one layer can be compensated by the next. **BRECQ** (Li et al., 2021) reconstructs a whole *block* — a residual block, or a transformer layer — at once, minimising the block output error weighted by the (diagonal) Fisher information of the block output, which approximates how much each output dimension matters to the final loss. Blocks are the sweet spot between layer-wise (too local) and network-wise (overfits the small calibration set). BRECQ was the first PTQ method to reach usable 2-bit-weight ResNets, and it can also search mixed precision with the same machinery.

<details class="walk" id="walk-brecq" data-walk="ptq/brecq"><summary>BRECQ and QDrop: judge a whole block, and train with half-quantized inputs</summary></details>

{% include spec.html id="qdrop" %}

**QDrop** (Wei et al., 2022) adds one insight: when reconstructing block *k*, the *activations* that block *k + 1* will see are also quantized, which perturbs the input. Train the rounding to be robust to that perturbation by randomly dropping activation quantization — each element is quantized with probability 0.5 and left in FP otherwise — during reconstruction. The flatter solution generalises better from the calibration set to real data, especially at W2A4 and W4A4.

{% include pfig.html id="qdrop" %}

<figure class="algo">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Block reconstruction with QDrop (BRECQ-style)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>network split into blocks B₁…B_K, calibration set D (~1 024 samples), FP outputs of each block</div>
<ol class="algo-lines">
<li data-note="Work through the network in order; each block sees inputs produced by the already-quantized blocks before it.">for k ← 1 … K:</li>
<li class="i1" data-note="Cache the quantized model’s inputs to block k, and the FP model’s outputs of block k (the target).">X̃ₖ ← quantized-prefix(D) ;  Yₖ ← FP-prefix-through-Bₖ(D)</li>
<li class="i1" data-note="Learnable parameters of the block: AdaRound variables for every weight, and (optionally) activation step sizes (LSQ).">θ ← {V for every weight in Bₖ, activation scales}</li>
<li class="i1" data-note="Typical: 20 000 iterations, mini-batches of 32.">repeat T steps:</li>
<li class="i2" data-note="QDrop: each activation element inside the block is fake-quantized with probability p = 0.5, otherwise passed in FP.">a ← where(rand &lt; p, fake_quant(a), a) <i>▷ inside Bₖ</i></li>
<li class="i2" data-note="Fisher-weighted output loss (BRECQ): squared gradient of the task loss w.r.t. the block output weighs each output dimension.">ℒ ← Σ diag(F) ⊙ (Bₖ(X̃ₖ; θ) − Yₖ)² + λ · round-reg(V)</li>
<li class="i2" data-note="Update rounding variables and scales.">θ ← θ − η∇ℒ</li>
<li class="i1" data-note="Harden the roundings, freeze the block, move on.">harden V; freeze Bₖ</li>
</ol>
<div class="algo-sig"><b>out</b>fully quantized network, block by block</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

## Sequential MSE and AdaScale

{% include spec.html id="seqmse" %}

Gradient-based rounding is expensive. **Sequential MSE** (Qualcomm AIMET) keeps the sequential, output-aware part and drops the gradients: walk the network in order and, for each layer, grid-search each output channel’s weight scale (its clipping) to minimise the error of *that channel’s output* on calibration data, given the already-quantized upstream. It recovers much of AdaRound’s gain at a fraction of the cost, and AIMET recommends it for INT4 weights on LLMs and CNNs bound for Snapdragon NPUs.

```python
import numpy as np
rng = np.random.default_rng(2)
W = rng.standard_t(df=5, size=(64, 256)) * 0.05
X = rng.standard_normal((256, 2048)) * np.exp(rng.uniform(-1, 1, (256, 1)))   # input channels of unequal energy
bits = 4; qmax = 2 ** (bits - 1) - 1

def quant_rows(W, clip):  s = (clip / qmax)[:, None]; return np.round(W / s).clip(-qmax, qmax) * s
absmax = np.abs(W).max(1)
grid = np.linspace(0.3, 1.0, 71)

def best_clip(objective):
    best = np.full(64, np.inf); clip = absmax.copy()
    for r in grid:
        e = objective(quant_rows(W, absmax * r))
        better = e < best; best[better] = e[better]; clip[better] = absmax[better] * r
    return clip

weight_mse = lambda Wq: ((W - Wq) ** 2).sum(1)                    # per-channel weight error
output_mse = lambda Wq: (((W - Wq) @ X) ** 2).sum(1)              # per-channel OUTPUT error (Sequential MSE)
for name, clip in [("absmax", absmax), ("weight-MSE clip", best_clip(weight_mse)), ("output-MSE clip (SeqMSE)", best_clip(output_mse))]:
    Y, Yq = W @ X, quant_rows(W, clip) @ X
    print(f"{name:26s} output SQNR {10*np.log10((Y**2).sum()/((Y-Yq)**2).sum()):5.2f} dB")
```

```text
absmax                     output SQNR 14.52 dB
weight-MSE clip            output SQNR 15.30 dB
output-MSE clip (SeqMSE)   output SQNR 15.93 dB
```

<details class="walk" id="walk-seqmse" data-walk="ptq/seqmse"><summary>Sequential MSE: choose each scale by the layer output</summary></details>

{% include spec.html id="adascale" %}

**AdaScale** (AIMET, experimental in 2025) is the gradient-based sibling for LLMs: per transformer block, learn the weight scales and clipping thresholds by gradient descent against the FP block output — the same idea as OmniQuant’s learnable weight clipping (Chapter 8) — recovering INT4 weight loss without touching the weights themselves.

<details class="walk" id="walk-adascale" data-walk="ptq/adascale"><summary>AdaScale: refine the range by gradient descent</summary></details>

## PTQ for vision transformers

{% include spec.html id="vitptq" %}

A ViT is a transformer that gets deployed like a CNN: image inputs, a phone or camera NPU, fixed scales. Two of its activations break a uniform fixed-scale grid.

- **After LayerNorm**, channel ranges differ widely, and an NPU wants one scale for the tensor. RepQ-ViT (Li et al., 2023) calibrates per channel first, then folds the per-channel factors into the LayerNorm parameters and the next layer’s weights. The deployed graph has a single scale again. It is the same move as cross-layer equalization.
- **After softmax**, most attention values are tiny and a few are close to 1. A uniform grid spends nearly all of its levels on the empty upper range. A **logarithmic** grid (log2, or log√2 for finer steps) puts its levels where the values are, and multiplying by a power of two is a shift.

```python
import numpy as np
rng = np.random.default_rng(0)
logits = rng.standard_normal((512, 197)) * 1.8                    # attention rows of a ViT with 197 tokens
A = np.exp(logits); A /= A.sum(1, keepdims=True); V = rng.standard_normal((197, 64))
bits = 4; n = 2 ** bits - 1
uniform = lambda a: np.round(a / a.max() * n) / n * a.max()
uclip = min((np.clip(np.round(A / (c / n)), 0, n) * c / n for c in np.linspace(.01, A.max(), 60)), key=lambda q: ((q - A) ** 2).mean())
logq = lambda a, r: np.where((k := np.round(-r * np.log2(a / a.max()))) <= n, 2.0 ** (-np.minimum(k, n) / r) * a.max(), 0)   # r = 1: log2, r = 2: log sqrt2
err = lambda q: np.linalg.norm((q - A) @ V) ** 2 / np.linalg.norm(A @ V) ** 2
print(f"values below 1 % : {(A < .01).mean():.0%}")
print(f"4-bit error of A·V: uniform {err(uniform(A)):.3f} | uniform, best clip {err(uclip):.3f} | log2 {err(logq(A, 1)):.3f} | log-sqrt2 {err(logq(A, 2)):.3f}")
```

```text
values below 1 % : 89%
4-bit error of A·V: uniform 0.117 | uniform, best clip 0.066 | log2 0.039 | log-sqrt2 0.015
```

At INT8 you rarely need any of this: per-channel weights and per-token or percentile ranges are usually enough. At W4A4, the methods above are what separates a working ViT from a broken one. In 2026 a second option gained ground, borrowed from LLMs: Hadamard rotations (Chapter 8).

<details class="walk" id="walk-vitptq" data-walk="ptq/vitptq"><summary>Attention maps in a vision transformer: two step sizes, or a logarithm</summary></details>

## The edge PTQ pipeline

These methods compose in a fixed order. This is the recipe AIMET, NNCF and most NPU vendors converge on for per-tensor INT8 CNNs (and INT4 weights where supported):

{% include recipe.html id="cnn-npu" %}

<div class="callout pitfall"><span class="ct">Pitfall</span>
<p>Quantize the graph the NPU will actually run. If the compiler fuses Conv+BN+ReLU, calibrate the fused op; if it fuses Add into the preceding conv’s requantization, the Add’s output range matters; if an op falls back to the CPU, its inputs and outputs get extra quantize/dequantize steps. Simulate with the vendor’s own quantization simulator (QNN, SNPE, Vela, TIDL) before you trust a PTQ accuracy number.</p>
</div>

<div class="callout ponder"><span class="ct">Open question</span>
<p>AdaRound, BRECQ and QDrop each move the objective a little closer to the true task loss — layer output, block output with Fisher weights, robustness to downstream noise. With modern GPUs, full-network reconstruction on a few thousand samples is affordable. Why does it still overfit, and is the answer more data, better regularisation, or distillation (Chapter 11)?</p>
</div>

## Crossing over: what LLMs took from here

Nearly every idea in this chapter has a descendant in the next two. Knowing the pairs saves learning them twice.

| CNN method (this chapter) | What changed on the way | LLM method |
|---|---|---|
| Cross-layer equalization | ReLU allowed a scale to pass *between* two layers. LayerNorm does not, so the scale moves between the norm and the next linear layer, and is chosen from activations | SmoothQuant, AWQ |
| Optimal Brain Quantization | A fixed column order lets all rows share one Cholesky factor | GPTQ |
| AdaRound | Signed gradient descent, 200 steps on a whole block, clip ranges learned as well | AutoRound |
| BRECQ | Block = one decoder layer; the Fisher weight is dropped | OmniQuant, EfficientQAT phase 1 |
| ZeroQ, GDFQ | The model is itself a generator, so it samples its own calibration text | LLM-QAT, self-generated calibration |
| Bias correction | Mostly unnecessary: LayerNorm and near zero-mean inputs hide the shift | – |
| BatchNorm re-estimation | No equivalent, because no running statistics are stored | – |

And in the other direction, bias correction deserves more respect than it gets from people arriving from LLMs. We quantized two CNNs to 4-bit weights with and without it:

{% include xres.html rows="w4-rtn-mse,w4-rtn-mse-bc,w4-awq,w4-awq-bc,w4-gptq,w4-gptq-bc" cap="Bias correction on 4-bit CNN weights" %}

Post-ReLU inputs have a positive mean, so any systematic weight error becomes a shift of the output mean, and it adds up over the layers. Subtracting it costs one forward pass. Do it **before** you judge a rounding method: without it you mostly compare how large a shift each method happens to leave behind.

<div class="callout pitfall"><span class="ct">Pitfall — re-estimating BatchNorm on the wrong images</span>
<p>BatchNorm re-estimation repairs statistics that compression has changed. It also replaces good statistics with whatever your images contain. Our calibration set has only 10 of the 1,000 ImageNet classes. Re-estimating the <em>untouched</em> FP32 network on it lowered agreement with the original to {{ site.data.crossover.resnet18.rows["fp32-bn"].agree }} % on ResNet-18, and GPTQ W4 fell from {{ site.data.crossover.resnet18.rows["w4-gptq"].agree }} % to {{ site.data.crossover.resnet18.rows["w4-gptq-bn"].agree }} %. Run this control first: re-estimate the original network and check that nothing changes. If it does, your images are not representative, or too few. The exception is a network that is already broken: at 2 bits, re-estimation lifted MobileNetV2 with GPTQ from {{ site.data.crossover.mobilenetv2.rows["w2-gptq"].top1 }} % to {{ site.data.crossover.mobilenetv2.rows["w2-gptq-bn"].top1 }} % top-1, because wrong statistics were by then the larger problem.</p>
</div>

## Key Takeaways

- Positive homogeneity lets CLE move scale between consecutive layers for free, equalising per-channel ranges so per-tensor INT8 works.
- Quantization shifts each output channel’s mean; bias correction subtracts it, analytically or from data.
- Weight changes invalidate BatchNorm statistics; re-estimate before folding.
- Data-free PTQ is possible: DFQ from BN statistics, ZeroQ by synthesising inputs that match them.
- Rounding to nearest is not optimal; AdaRound learns up/down per weight against the layer output, BRECQ per block with Fisher weights, QDrop with robustness to activation noise.
- Sequential MSE gets much of the benefit by grid-searching per-channel clipping against output error, no gradients needed.
- OBQ rounds one weight at a time and lets the others absorb the error through the inverse Hessian. GPTQ is OBQ with a fixed order.
- Vision transformers need per-channel calibration after LayerNorm and a logarithmic grid after softmax to survive at 4 bits.
- On CNNs, always apply bias correction before comparing rounding methods. Re-estimate BatchNorm only on images that represent the training data.

## Check Yourself

<details class="check"><summary>Why can CLE not be applied across a SiLU or GELU?</summary>
<p>They are not positively homogeneous: SiLU(s·x) ≠ s·SiLU(x) for s ≠ 1, so moving a scale through the activation changes the function. CLE needs ReLU-like activations (and ReLU6 only where its upper clip is inactive or replaced).</p></details>
<details class="check"><summary>Bias correction needs E[x]. Where does the data-free version get it?</summary>
<p>From the preceding BatchNorm: the pre-activation is approximately 𝒩(β, γ²) per channel, so the mean of its ReLU is computable in closed form (a clipped-Gaussian expectation) from β and γ.</p></details>
<details class="check"><summary>AdaRound keeps the RTN grid and scale. What does it change, and why can that help?</summary>
<p>Only whether each weight rounds down or up. Choosing the roundings jointly lets errors in different weights cancel in the layer output (which depends on correlated inputs), so the output error can be much lower than RTN even though each weight individually may be farther from its FP value.</p></details>
<details class="check"><summary>Why does QDrop randomly skip activation quantization during reconstruction?</summary>
<p>At inference, block k’s output is quantized before block k+1 sees it, perturbing its input. Training block k’s rounding under random partial activation quantization makes the solution robust to that perturbation (a flatter minimum), which generalises better from the small calibration set.</p></details>
<details class="check"><summary>Sequential MSE and AdaRound both use output error. What is the practical difference?</summary>
<p>Sequential MSE only chooses each channel’s scale/clip by grid search (no gradients, seconds per layer); AdaRound learns a rounding variable for every weight by gradient descent (minutes per layer). AdaRound has more freedom and usually wins at very low bits; SeqMSE is much cheaper and captures most of the gain at 4 bits.</p></details>
<details class="check"><summary>Why could OBQ be used on ResNet-50 but not on a 70 B language model?</summary>
<p>Its greedy order differs per output row, so every row needs its own inverse Hessian, updated after each weight. A CNN layer has a few hundred rows; an LLM layer has thousands, each with thousands of inputs. GPTQ uses one fixed order, so all rows share a single factorisation.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Data-Free Quantization Through Weight Equalization and Bias Correction | Nagel et al., ICCV 2019 | [arXiv:1906.04721](https://arxiv.org/abs/1906.04721) | CLE, bias correction, DFQ |
| Up or Down? Adaptive Rounding for Post-Training Quantization | Nagel et al., ICML 2020 | [arXiv:2004.10568](https://arxiv.org/abs/2004.10568) | AdaRound |
| BRECQ | Li et al., ICLR 2021 | [arXiv:2102.05426](https://arxiv.org/abs/2102.05426) | Block reconstruction, Fisher weighting |
| QDrop | Wei et al., ICLR 2022 | [arXiv:2203.05740](https://arxiv.org/abs/2203.05740) | Random activation-quantization dropping |
| ZeroQ | Cai et al., CVPR 2020 | [arXiv:2001.00281](https://arxiv.org/abs/2001.00281) | Distilled data |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | BN re-estimation, the standard pipeline |
| AIMET: Sequential MSE | Qualcomm | [docs](https://quic.github.io/aimet-pages/AimetDocs/featureguide/seq_mse.html) | SeqMSE |
| AIMET: AdaScale | Qualcomm | [docs](https://quic.github.io/aimet-pages/AimetDocs/featureguide/adascale.html) | AdaScale |
| Accurate Post Training Quantization With Small Calibration Sets (AdaQuant) | Hubara et al., ICML 2021 | [arXiv:2006.10518](https://arxiv.org/abs/2006.10518) | Layer-wise weight optimisation variant |
| Optimal Brain Compression (OBQ) | Frantar & Alistarh, NeurIPS 2022 | [arXiv:2208.11580](https://arxiv.org/abs/2208.11580) | Greedy Hessian-aware rounding for CNNs |
| RepQ-ViT | Li et al., ICCV 2023 | [arXiv:2212.08254](https://arxiv.org/abs/2212.08254) | Scale reparameterization, log√2 attention quantizer |
| Generative Low-bitwidth Data Free Quantization (GDFQ) | Xu et al., ECCV 2020 | [arXiv:2003.03603](https://arxiv.org/abs/2003.03603) | Generator matched to BatchNorm statistics |
| GENIE: Show Me the Data for Quantization | Jeon et al., CVPR 2023 | [arXiv:2212.04780](https://arxiv.org/abs/2212.04780) | Latent-optimised zero-shot quantization |

---

**Next:** [Chapter 7 — LLM Weight-Only PTQ](07_llm_weight_only.md) — the same idea, error-aware rounding, scaled to billion-parameter transformers with a Hessian: GPTQ, AWQ and the vector quantizers that reach 2 bits.

[← Back to Contents](./README.md)
