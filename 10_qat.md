---
title: "Quantization-Aware Training"
description: "Training with the quantizer in the loop: fake-quant and the straight-through estimator, BatchNorm folding during QAT, learned step sizes (LSQ, LSQ+) and clipping (PACT), QAT for LLMs (LLM-QAT, EfficientQAT, ParetoQ), ternary models trained from scratch (BitNet b1.58), and FP8/FP4 low-precision training."
techniques: [qat, lsq, pact, llmqat, paretoq, bitnet, lptrain, apot, dampen, a2q, bnn]
related:
  - { id: training-qat, why: "The training loops QAT plugs into." }
  - { id: langmod-kd, why: "QAD — QAT with a distillation loss — for LLMs." }
  - { id: pytorch, why: "Custom autograd functions and module hooks used here." }
---

[← Back to Contents](./README.md)

# Quantization-Aware Training

> **The one-sentence version:** Rounding has zero gradient almost everywhere, so QAT pretends it is the identity in the backward pass (the straight-through estimator) while keeping it in the forward pass — and with learned step sizes and enough steps, the weights settle where the grid costs nothing.

Post-training methods choose a grid, roundings and transforms for fixed weights. QAT lets the *weights* move. It costs a fraction of the original training — typically 1–10 % of the tokens or epochs — and buys what PTQ cannot: near-lossless 4-bit activations on small models, usable 2-bit and ternary networks, and recovery of the last point of accuracy when PTQ leaves too much behind.

## Fake-quant and the straight-through estimator

{% include spec.html id="qat" %}

QAT inserts a quantize→dequantize pair (Chapter 3) wherever the deployed model will quantize — weights, activations, sometimes gradients — so the forward pass sees exactly the deployed numerics. The backward pass needs $\partial\hat x/\partial x$ for $\hat x = s\cdot\operatorname{clip}(\operatorname{round}(x/s))$, which is zero almost everywhere. The **straight-through estimator** (STE; Bengio et al., 2013) replaces it with 1 inside the clipping range and 0 outside:

$$\frac{\partial \hat x}{\partial x} \approx \mathbb{1}\big[q_{\min} s \le x \le q_{\max} s\big].$$

<figure class="algo" data-fig="ste" data-intro="One QAT training step. The only difference from normal training is the fake-quant nodes and their straight-through gradient.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Quantization-aware training step (STE)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>FP master weights W, quantizer scales s (calibrated by PTQ, optionally learnable), batch (x, y)</div>
<ol class="algo-lines">
<li data-s="0" data-note="Forward with simulated quantization: each weight (and activation) goes through a quantize-dequantize. The loss sees exactly what the integer model will compute.">Ŵ ← s · clip(round(W / s), q_min, q_max)</li>
<li data-s="0" data-note="Activations are fake-quantized at the points where the deployed graph quantizes them (after fused conv+BN+ReLU, before matmuls).">â ← fake_quant(a) at each quantized activation</li>
<li data-s="0" data-note="Ordinary loss — task loss, or a distillation loss to the FP teacher (QAD, Chapter 11).">ℒ ← loss(f(x; Ŵ, â), y)</li>
<li data-s="1" data-note="Backward: through round(), use the identity (STE) inside the clip range and zero outside — so clipped values stop receiving gradient.">∂ℒ/∂W ← ∂ℒ/∂Ŵ · 𝟙[in range] <i>▷ STE</i></li>
<li data-s="1" data-note="The FP master weights are updated with the usual optimiser; small updates accumulate until a weight crosses a rounding boundary.">W ← W − η ∂ℒ/∂W</li>
<li data-s="1" data-note="Observers update (EMA min–max) for activations, or scales are learned (LSQ). Freeze them and BN statistics for the last part of training.">update / learn scales; freeze BN + observers near the end</li>
</ol>
<div class="algo-sig"><b>out</b>weights adapted to the grid; export the integer model from the final W and s</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import torch, torch.nn as nn
torch.manual_seed(0)

class FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s, qmax):
        ctx.save_for_backward(x, s); ctx.qmax = qmax
        return torch.clamp(torch.round(x / s), -qmax, qmax) * s
    @staticmethod
    def backward(ctx, g):
        x, s = ctx.saved_tensors
        return g * ((x / s).abs() <= ctx.qmax).to(g.dtype), None, None      # STE: pass-through inside the range

class QLinear(nn.Linear):
    bits = 2
    def forward(self, x):
        qmax = 2 ** (self.bits - 1) - 1 if self.bits > 2 else 1                # 2 bits -> ternary {-1, 0, 1}
        s = (self.weight.abs().mean(1, keepdim=True) * 1.5).detach() / qmax
        return nn.functional.linear(x, FakeQuantSTE.apply(self.weight, s, qmax), self.bias)

# a synthetic 10-class task
X = torch.randn(8192, 32); W_true = torch.randn(32, 10); y = (X @ W_true + 0.3 * torch.randn(8192, 10)).argmax(1)
Xte = torch.randn(4096, 32); yte = (Xte @ W_true).argmax(1)
def make(cls): return nn.Sequential(cls(32, 128), nn.ReLU(), cls(128, 128), nn.ReLU(), cls(128, 10))
def train(model, steps, lr):
    opt = torch.optim.Adam(model.parameters(), lr)
    for _ in range(steps):
        idx = torch.randint(0, 8192, (256,)); opt.zero_grad()
        nn.functional.cross_entropy(model(X[idx]), y[idx]).backward(); opt.step()
    return model
acc = lambda m: (m(Xte).argmax(1) == yte).float().mean().item()

fp = train(make(nn.Linear), 3000, 3e-3)
ptq = make(QLinear); ptq.load_state_dict(fp.state_dict())                  # quantize, no training
qat = make(QLinear); qat.load_state_dict(fp.state_dict()); train(qat, 1500, 1e-3)
print(f"FP32 {acc(fp):.3f} | ternary PTQ {acc(ptq):.3f} | ternary QAT (STE, 1500 steps) {acc(qat):.3f}")
```

```text
FP32 0.919 | ternary PTQ 0.807 | ternary QAT (STE, 1500 steps) 0.859
```

<details class="walk" id="walk-qat" data-walk="qat/qat"><summary>Quantization-aware training: one step with fake quantization</summary></details>

### Practical QAT

- **Start from a good PTQ.** Initialise scales from calibration (or the PTQ result) so training starts near the answer; QAT then needs 1–10 % of the original schedule.
- **Fold BatchNorm — but simulate it.** The deployed conv has BN folded in, so QAT must quantize the *folded* weight. The standard trick runs the conv twice (once to get batch statistics, once with the folded, fake-quantized weight) and corrects the output scale, then **freezes BN statistics** for the last part of training so the folded weights stop moving (Krishnamoorthi, 2018; PyTorch’s `fuse_modules_qat`).
- **Freeze observers late.** EMA observers chase the moving weights; freeze them once training settles.
- **Lower learning rate.** 1–10 % of the original peak; large steps make weights oscillate across rounding boundaries (an effect studied as *weight oscillation*, Nagel et al., 2022).
- **Distil.** A KD loss to the FP model almost always beats the task loss alone (Chapter 11) — for LLMs, it is the whole game (QAD).

## LSQ: learn the step size

{% include spec.html id="lsq" %}

Calibrated scales are frozen guesses. **Learned Step Size Quantization** (Esser et al., 2019) makes the step $s$ a parameter and derives its gradient through the rounding. With $v$ the input and $\hat v = s\cdot\operatorname{round}(\operatorname{clip}(v/s, -Q_N, Q_P))$:

$$\frac{\partial \hat v}{\partial s} = \begin{cases} -v/s + \operatorname{round}(v/s) & -Q_N < v/s < Q_P \\ -Q_N & v/s \le -Q_N \\ Q_P & v/s \ge Q_P \end{cases}$$

The interior term is the (negated) rounding residual — sensitive to *where* in its bin each value sits, which is exactly the information a range-based scale ignores. LSQ scales the step’s gradient by $g = 1/\sqrt{N\,Q_P}$ ($N$ = elements sharing the step) so the step learns at a rate comparable to the weights. **LSQ+** (Bhalgat et al., 2020) adds a learnable offset for asymmetric activations (Swish, H-swish) and a better initialisation. LSQ remains one of the strongest QAT quantizers; NVIDIA’s ModelOpt added LSQ and a dual-scale variant for NVFP4 QAD in 2026.

```python
import torch
torch.manual_seed(1)

class LSQ(torch.nn.Module):
    def __init__(self, bits, init_from, signed=True):
        super().__init__()
        self.qn, self.qp = (2 ** (bits - 1), 2 ** (bits - 1) - 1) if signed else (0, 2 ** bits - 1)
        self.s = torch.nn.Parameter(2 * init_from.abs().mean() / self.qp ** 0.5)     # LSQ initialisation
    def forward(self, v):
        g = 1.0 / (v.numel() * self.qp) ** 0.5
        s = self.s * g + (self.s - self.s * g).detach()                   # gradient scaled by g, value unchanged
        x = torch.clamp(v / s, -self.qn, self.qp)
        x = x + (torch.round(x) - x).detach()                               # STE for round()
        return x * s

w = torch.randn(4096) * 0.05
q = LSQ(bits=3, init_from=w); opt = torch.optim.Adam(q.parameters(), lr=1e-3)
mse = lambda: ((q(w) - w) ** 2).mean().item()
print(f"init step {q.s.item():.5f}  MSE {mse():.3e}")
for _ in range(300):
    opt.zero_grad(); ((q(w) - w) ** 2).mean().backward(); opt.step()
best = min((((torch.clamp(torch.round(w / s), -4, 3) * s - w) ** 2).mean().item(), s) for s in torch.linspace(0.005, 0.05, 400))
print(f"learned step {q.s.item():.5f}  MSE {mse():.3e}   (grid-search optimum: step {best[1]:.5f}, MSE {best[0]:.3e})")
```

```text
init step 0.04631  MSE 1.787e-04
learned step 0.03073  MSE 9.991e-05   (grid-search optimum: step 0.03015, MSE 9.963e-05)
```

Learning the step against the weight MSE recovers the grid-search optimum; in real QAT the step is learned against the *task loss*, which is where it beats any calibrator.

<details class="walk" id="walk-lsq" data-walk="qat/lsq"><summary>LSQ: learn the step size together with the weights</summary></details>

## PACT: learn the activation clip

{% include spec.html id="pact" %}

**PACT** (Choi et al., 2018) replaces ReLU with a clipped ReLU whose ceiling $\alpha$ is learned: $y = \operatorname{clip}(x, 0, \alpha)$, then quantize $[0, \alpha]$ uniformly. The gradient with respect to $\alpha$ is 1 for inputs above $\alpha$ and 0 below, so $\alpha$ grows when clipping hurts and an L2 penalty pulls it down otherwise. PACT was the first method to make 4-bit (and 2-bit, for weights) ImageNet CNNs close to FP accuracy; LSQ subsumes it for most uses, but PACT’s explicit clip is still what FPGA flows (Brevitas’ `QuantReLU` with a learned `max_val`) often use.

<details class="walk" id="walk-pact" data-walk="qat/pact"><summary>PACT: learn where the ReLU should stop</summary></details>

## When low-bit QAT will not settle: oscillation

{% include spec.html id="dampen" %}

At 4 bits and below, some weights never converge. If the best value lies between two grid points, the straight-through gradient pushes the latent weight up while it rounds down, and down once it rounds up. It flips across the threshold for the rest of training. Nagel et al. (2022) showed two consequences: the BatchNorm statistics are corrupted because the integer weights keep moving, and training ends on an arbitrary side. Depthwise layers suffer most, because one flipped weight out of nine is a large change.

```python
import torch
torch.manual_seed(0)
s = 0.1; target = torch.rand(1000) * 0.6 - 0.3                    # best real value of each weight, usually between grid points
def train(mode, steps=2000, lr=0.02):
    w = target + 0.02 * torch.randn(1000); flips = torch.zeros(1000); frozen = torch.zeros(1000, dtype=torch.bool)
    freq = torch.zeros(1000); prev = torch.round(w / s)
    for t in range(steps):
        q = torch.round(w / s) * s
        g = q - target + 0.02 * torch.randn(1000)                  # straight-through gradient of (q - target)^2 / 2, with mini-batch noise
        if mode == "dampen": g = g + min(1.5, 3 * t / steps) * (w - q)     # pull the latent weight to its bin centre, more strongly over time
        w = torch.where(frozen, w, w - lr * g); now = torch.round(w / s); f = (now != prev).float(); prev = now
        freq = 0.98 * freq + 0.02 * f
        if mode == "freeze" and t > 200: new = (freq > 0.02) & ~frozen; w[new] = prev[new] * s; frozen |= new
        if t >= steps - 500: flips += f
    return (flips > 0).float().mean().item(), ((torch.round(w / s) * s - target).abs().mean()).item()
for m in ("plain STE", "dampen", "freeze"):
    a, e = train(m); print(f"{m:10s} weights still flipping in the last 500 steps: {a:4.0%}   mean |error| {e:.4f}")
```

```text
plain STE  weights still flipping in the last 500 steps:  97%   mean |error| 0.0332
dampen     weights still flipping in the last 500 steps:   0%   mean |error| 0.0251
freeze     weights still flipping in the last 500 steps:   1%   mean |error| 0.0323
```

Dampening adds the regulariser $\lambda\Vert w - \hat w\Vert^2$ with $\lambda$ rising during training. Freezing fixes any weight that flips more often than a threshold. If you do neither, at least re-estimate BatchNorm on representative images after the last step.

<div class="lab" data-lab="ste" id="lab-ste"><noscript>Interactive lab: A single weight trained with the straight-through estimator: oscillation, learning rate and dampening.</noscript></div>

<details class="walk" id="walk-dampen" data-walk="qat/dampen"><summary>Oscillation: a weight that cannot settle, and how to calm it</summary></details>

## Weights as shifts: power-of-two grids

{% include spec.html id="apot" %}

If every weight is $\pm 2^{-k}$, a multiplication is a bit shift. Plain powers of two have a flaw: adding a bit only adds levels near zero, while the gap between ½ and 1 stays. **APoT** (Li et al., 2020) builds each level as a *sum* of two powers of two, one shift-and-add more, and fills that gap.

```python
import numpy as np
from itertools import product
rng = np.random.default_rng(0); w = rng.standard_normal(200_000)
uniform = np.arange(8) / 7
pot = np.array([0] + [2.0 ** -k for k in range(7)])                              # 4 bits with sign: 8 magnitudes
apot = np.unique([a + b for a, b in product([0, 1, 2 ** -2, 2 ** -4], [0, 2 ** -1])]); apot = apot / apot.max()   # one term from each set
def mse(levels):                                                                   # best clip, then nearest level
    def e(c):
        L = np.sort(levels) * c; a = np.abs(w); i = np.searchsorted((L[1:] + L[:-1]) / 2, a); return ((L[i] - a) ** 2).mean()
    return min(e(c) for c in np.linspace(1, 5, 60))
for n, L in (("uniform INT4", uniform), ("power of two", pot), ("APoT", apot)):
    print(f"{n:13s} MSE {mse(L):.5f}   levels {np.round(np.sort(L), 3)}")
```

```text
uniform INT4  MSE 0.01299   levels [0.    0.143 0.286 0.429 0.571 0.714 0.857 1.   ]
power of two  MSE 0.03794   levels [0.    0.016 0.031 0.062 0.125 0.25  0.5   1.   ]
APoT          MSE 0.01568   levels [0.    0.042 0.167 0.333 0.375 0.5   0.667 1.   ]
```

The uniform grid is hard to beat on error alone; the reason to use shifts is the hardware. On an FPGA they save DSP slices, on an ASIC they save multiplier area. FP4 (E2M1) is the industrial version: one mantissa bit makes every magnitude a power of two or 1.5 times one.

<details class="walk" id="walk-apot" data-walk="qat/apot"><summary>Powers of two: multiply by shifting</summary></details>

## Guarantee the accumulator: A2Q

{% include spec.html id="a2q" %}

An INT8 × INT8 product fits in 16 bits, but a dot product adds hundreds of them, so hardware carries 32-bit accumulators. On an FPGA, or in 16-bit SIMD lanes, that accumulator costs more than the multiplier. The largest possible sum is known exactly: with unsigned $N$-bit inputs,

$$\Big|\sum_i w_i x_i\Big| \le \|w\|_1\,(2^N - 1) \le 2^{P-1} - 1 .$$

So a $P$-bit accumulator cannot overflow if the ℓ1 norm of each channel’s integer weights stays under a bound. **A2Q** (Colbert et al., 2023) trains with that bound built in, through a weight normalisation on the ℓ1 norm. Because ℓ1 constraints favour zeros, the weights also become sparse.

```python
import numpy as np
rng = np.random.default_rng(0); n, N = 256, 8                       # 256 inputs per output, unsigned 8-bit activations
w = np.round(np.clip(rng.standard_normal(n) * 40, -127, 127)).astype(int)
worst = np.abs(w).sum() * (2 ** N - 1)
print(f"INT8 weights, l1 = {np.abs(w).sum()}: safe accumulator = {int(np.ceil(np.log2(worst + 1))) + 1} bits")
for P in (20, 16):
    bound = (2 ** (P - 1) - 1) // (2 ** N - 1)
    lo, hi = 0.0, np.abs(w).max()                                  # Euclidean projection onto the l1 ball = soft threshold
    for _ in range(50):
        t = (lo + hi) / 2; lo, hi = (t, hi) if np.maximum(np.abs(w) - t, 0).sum() > bound else (lo, t)
    v = np.trunc(np.sign(w) * np.maximum(np.abs(w) - hi, 0)).astype(int)
    x = np.where(v > 0, 255, 0); assert (v * x).sum() < 2 ** (P - 1)   # the worst input cannot overflow
    print(f"P = {P}: l1 must be <= {bound:5d}  -> projected weights are {np.mean(v == 0):.0%} zero")
```

```text
INT8 weights, l1 = 8359: safe accumulator = 23 bits
P = 20: l1 must be <=  2056  -> projected weights are 63% zero
P = 16: l1 must be <=   128  -> projected weights are 96% zero
```

The second row shows why this has to be training and not post-processing: at 16 bits almost nothing is left of the original weights.

<details class="walk" id="walk-a2q" data-walk="qat/a2q"><summary>A2Q: a weight norm that makes overflow impossible</summary></details>

## Binary networks: one bit for everything

{% include spec.html id="bnn" %}

With weights and activations in {−1, +1}, a dot product of 64 values is one XNOR and one population count. **XNOR-Net** (Rastegari et al., 2016) added a real-valued scale per channel. **ReActNet** (Liu et al., 2020) added learned shifts before the sign function and distillation, and reached 69.4 % ImageNet top-1 (reported), about the level of a full-precision ResNet-18. The first and last layers stay at 8 bits. **RBNN** (Lin et al., 2020) rotates the full-precision weights towards their binary version during training and reports 59.9 % top-1 on ResNet-18. The rotation stays in the training script, so nothing is added at inference. [Chapter 8](08_outliers_and_w4a4.md#rotations-on-cnns) compares it with the rotations used on LLMs.

```python
import numpy as np
rng = np.random.default_rng(0); n = 512
a, w = rng.standard_normal(n), rng.standard_normal(n)
bits = lambda v: np.packbits(v > 0)                                 # +1 -> 1, -1 -> 0
pop = np.unpackbits(~(bits(a) ^ bits(w))).sum()                     # XNOR, then count the ones
print("popcount dot product:", 2 * int(pop) - n, "| direct:", int(np.sign(a) @ np.sign(w)))
print(f"storage: {n * 4} bytes FP32 -> {n // 8} bytes; {n} multiply-adds -> {n // 64} XNOR + popcount on 64-bit words")
```

```text
popcount dot product: 32 | direct: 32
storage: 2048 bytes FP32 -> 64 bytes; 512 multiply-adds -> 8 XNOR + popcount on 64-bit words
```

Binary networks make sense on FPGAs and custom silicon, where the popcount tree is tiny. On hardware with INT8 or INT4 engines an ordinary 4-bit network is almost always the better trade.

<details class="walk" id="walk-bnn" data-walk="qat/bnn"><summary>Binary networks: a dot product with XNOR and a bit count</summary></details>

## QAT for LLMs

{% include spec.html id="llmqat" %}

Full QAT of a large language model is a pre-training-scale job, so LLM QAT methods are about **what data** and **which parameters**:

- **LLM-QAT** (Liu et al., 2023) uses **data-free** distillation: generate training text from the FP model itself (sampling with a mix of greedy and stochastic decoding), then QAT with a KD loss on those generations — weights, activations *and* the KV cache quantized.
- **EfficientQAT** (Chen et al., 2024) splits training in two: **block-wise** training of all parameters (block-AP, a block-reconstruction QAT in the spirit of BRECQ) followed by **end-to-end training of only the quantization step sizes** (E2E-QP). It reported a 2-bit Llama-2-70B within a few points of FP16 after ~41 hours on a single A100.
- **QAT recipes in torchao and ModelOpt** make LLM QAT a configuration change; the 2026 default for production is to use a *distillation* objective — QAD (Chapter 11).

```python
# no-run — torchao QAT (prepare -> fine-tune -> convert); API as of torchao 0.13+
from torchao.quantization import quantize_, Int8DynamicActivationInt4WeightConfig
from torchao.quantization.qat import QATConfig

base = Int8DynamicActivationInt4WeightConfig(group_size=32)
quantize_(model, QATConfig(base, step="prepare"))     # insert fake-quant modules
train(model)                                           # your usual fine-tuning loop (ideally with a KD loss)
quantize_(model, QATConfig(base, step="convert"))     # swap in real quantized modules for export
```

<details class="walk" id="walk-llmqat" data-walk="qat/llmqat"><summary>QAT for language models: block by block, then the steps alone</summary></details>

## ParetoQ: what bit-width should you train?

{% include spec.html id="paretoq" %}

ParetoQ (Liu et al., Meta, 2025) asked the question carefully: with a fixed training recipe tuned *per bit-width*, where on the size–accuracy Pareto front do 1, 1.58, 2, 3 and 4 bits sit? Its findings reshaped the low-bit debate:

- There is a **learning transition between 2 and 3 bits**: at 3–4 bits the QAT model stays close to its pre-trained weights (QAT is “compensation”); at 2 bits and below it learns substantially different representations (QAT is “reconstruction”) and needs more tokens.
- The best quantizer differs by width — different ranges and grids for ternary and 2-bit (a “stretched elastic” quantizer) than for 3–4 bits.
- Spending ~90 % of the budget on full-precision pre-training and ~10 % on QAT is close to optimal.
- **Ternary, 2-bit and 3-bit** models sit on the Pareto front alongside 4-bit, beating it at equal memory in several settings — a ternary 600 M model outperformed the previous best ternary 3 B model (reported).

<details class="walk" id="walk-paretoq" data-walk="qat/paretoq"><summary>ParetoQ: one budget, more weights or more bits?</summary></details>

## BitNet b1.58: ternary from scratch

{% include spec.html id="bitnet" %}

BitNet b1.58 (Ma et al., 2024) trains with ternary weights from the start: a **BitLinear** layer scales weights by their absolute mean, rounds to $\lbrace-1, 0, +1\rbrace$, and quantizes activations to 8 bits per token with absmax; the STE carries gradients to FP latent weights. Inference matmuls need only additions and subtractions. **BitNet b1.58 2B4T** (2025) — 2 B parameters trained on 4 T tokens — was reported to match leading full-precision models of its size, with a non-embedding memory footprint of about 0.4 GB, and runs on CPUs through `bitnet.cpp`.

```python
import torch
torch.manual_seed(2)

def absmean_ternary(W, eps=1e-5):
    gamma = W.abs().mean()
    return torch.clamp(torch.round(W / (gamma + eps)), -1, 1), gamma

def absmax_int8_per_token(x):
    s = 127 / x.abs().amax(-1, keepdim=True).clamp(min=1e-5)
    return torch.clamp(torch.round(x * s), -128, 127), s

W = torch.randn(1024, 1024) * 0.02; x = torch.randn(4, 1024)
Wt, gamma = absmean_ternary(W); xq, sx = absmax_int8_per_token(x)
y = (xq @ Wt.T) * gamma / sx                                     # integer adds/subs, then one rescale
frac = [(Wt == v).float().mean().item() for v in (-1, 0, 1)]
print("ternary fractions (-1, 0, +1):", [round(f, 3) for f in frac])
print(f"entropy of the codes: {-sum(f * torch.log2(torch.tensor(f)).item() for f in frac):.3f} bits (max log2 3 = 1.585)")
print(f"relative error of BitLinear output vs FP (untrained weights): {((y - x @ W.T).norm() / (x @ W.T).norm()).item():.3f}")
```

```text
ternary fractions (-1, 0, +1): [0.345, 0.311, 0.345]
entropy of the codes: 1.583 bits (max log2 3 = 1.585)
relative error of BitLinear output vs FP (untrained weights): 0.517
```

The last number is the point: applied *post hoc* to FP weights, ternarisation is very lossy. BitNet works because the network is trained under the constraint from the first step — QAT at pre-training scale.

<details class="walk" id="walk-bitnet" data-walk="qat/bitnet"><summary>BitNet b1.58: weights of −1, 0 and +1</summary></details>

## Low-precision training: FP8 and FP4

{% include spec.html id="lptrain" %}

The far end of QAT is to run the *training* matmuls themselves in low precision, so the trained model is natively low-precision and needs no PTQ:

- **FP8 training** is production practice on Hopper and Blackwell. Per-tensor *delayed scaling* (Transformer Engine) gave way to finer schemes: DeepSeek-V3 (2024) trained a 671 B MoE with E4M3 everywhere, **1 × 128 tile scales for activations and 128 × 128 block scales for weights**, and periodic promotion of partial sums to FP32 to fix limited tensor-core accumulation precision. **MXFP8** puts the block scaling in hardware on Blackwell.
- **FP4 training** arrived in 2025. **Quartet** (Castro et al.) trains with all matmuls in MXFP4 and is near-lossless in the large-data regime; NVIDIA’s **NVFP4 pre-training** recipe uses random Hadamard transforms on the weight-gradient inputs, 2-D 16×16 block scaling for weights so forward and backward see consistent quantization, stochastic rounding for gradients, and a few layers kept in BF16.

**Stochastic rounding** is what makes low-precision gradients work: round up with probability equal to the fractional part, so the expected value is exact and tiny updates are not systematically lost.

```python
import numpy as np
rng = np.random.default_rng(3)
grid = 0.25                                      # coarse grid, e.g. an FP4 binade
w, update, steps = 1.0, 0.01, 1000               # many updates smaller than half a grid step

def rtn(x): return np.round(x / grid) * grid
def sr(x):  return (np.floor(x / grid) + (rng.random() < (x / grid - np.floor(x / grid)))) * grid

w_rtn = w
for _ in range(steps): w_rtn = rtn(w_rtn + update)
runs = []
for _ in range(200):                             # stochastic rounding is random: look at many runs
    w_sr = w
    for _ in range(steps): w_sr = sr(w_sr + update)
    runs.append(w_sr)
print(f"exact: {w + steps * update:.2f} | round-to-nearest: {w_rtn:.2f} (every update lost) | "
      f"stochastic rounding: {np.mean(runs):.2f} +/- {np.std(runs):.2f} over 200 runs")
```

```text
exact: 11.00 | round-to-nearest: 1.00 (every update lost) | stochastic rounding: 10.98 +/- 1.54 over 200 runs
```

<details class="walk" id="walk-lptrain" data-walk="qat/lptrain"><summary>Training in FP8: which tensor is rounded where</summary></details>

## Crossing over: QAT between CNNs and LLMs

| From | To | What carries over, and what does not |
|---|---|---|
| CNN: LSQ | LLM: scale training in EfficientQAT, LSQ in NVFP4 QAD | the same gradient. LLMs often train *only* the scales, because weights are too many |
| CNN: BN folding, dampening | LLM | not needed: no BatchNorm, small learning rates |
| CNN: XNOR-Net, ternary nets | LLM: BitNet b1.58 | weights stay ternary, activations go back up to 8 bits |
| LLM: KL-only distillation (QAD) | CNN QAT | recommended. Train against the FP32 network’s softmax instead of the labels. Unlabelled images from your domain are enough |
| LLM: self-generated data (LLM-QAT) | CNN | needs a generator or BatchNorm-matched images ([Chapter 6](06_classic_ptq.md)), because a classifier cannot sample its own inputs |
| LLM: block-wise first, end-to-end second (EfficientQAT) | CNN | works, and it saves memory at high resolution: reconstruct blocks, then tune all scales together |
| LLM: ParetoQ’s budget advice | CNN | same direction: 3–4 bits need a short fine-tune, 2 bits and below behave like a new training run |

## Choosing a QAT method

| Situation | Method |
|---|---|
| CNN/ViT, INT8 or INT4 for an NPU, PTQ drop > 1 % | QAT with STE + LSQ, BN folding simulation, few epochs |
| LLM, PTQ (FP8/NVFP4/INT4) drop too large | QAD (Chapter 11) — QAT with KL to the BF16 model |
| LLM at 2–3 bits | EfficientQAT, ParetoQ-style QAT with tens of billions of tokens |
| Designing a new model for minimal memory | ternary from scratch (BitNet b1.58) |
| Training cost itself | FP8 (Hopper), MXFP8/NVFP4 (Blackwell) training |
| MobileNet-type CNN at 4 bits or below | LSQ plus oscillation dampening or freezing, distilled from FP32 |
| FPGA / arbitrary widths | Brevitas QAT with per-layer bit-widths (Chapters 5, 19); A2Q for narrow accumulators, APoT for shift-add engines |
| Extreme energy limits on custom logic | binary networks (ReActNet) |

<div class="callout ponder"><span class="ct">Open question</span>
<p>The STE is a biased gradient estimator with no convergence guarantee, yet it works remarkably well. Alternatives (smooth relaxations, mirror descent, proximal methods) rarely beat it at scale. Is the STE secretly the right thing — and if so, what is it actually optimising?</p>
</div>

## Key Takeaways

- QAT simulates quantization in the forward pass and uses the straight-through estimator in the backward pass.
- Start from PTQ scales, use a low learning rate, simulate BN folding and freeze BN/observers late, and distil from the FP model.
- LSQ learns the step size through the rounding residual; PACT learns the activation clip.
- LLM QAT is about data and parameters: self-generated data (LLM-QAT), block-wise then scale-only training (EfficientQAT), per-bit recipes (ParetoQ).
- Ternary models work when trained ternary from scratch (BitNet b1.58); post-hoc ternarisation does not.
- FP8 training is standard; FP4 training (Quartet, NVFP4) relies on Hadamard transforms, careful block scaling and stochastic rounding.
- Low-bit depthwise QAT oscillates: dampen or freeze the weights that keep flipping.
- For custom hardware the grid itself is a design choice: shifts (APoT), a guaranteed accumulator width (A2Q), or XNOR and popcount (binary networks).

## Check Yourself

<details class="check"><summary>Why does the STE zero the gradient outside the clipping range?</summary>
<p>Clipped values do not change the output when they move slightly (the forward function is flat there), so passing gradient through would push them further out without effect; zeroing it also stops weights from drifting far outside the representable range.</p></details>
<details class="check"><summary>What information does LSQ’s step gradient use that a min–max range does not?</summary>
<p>The rounding residual round(v/s) − v/s of every in-range value, i.e. where each value sits inside its bin. Moving s changes all residuals, and the gradient of the loss with respect to s aggregates those effects — so the step adapts to the distribution of values and to the loss, not just to the extremes.</p></details>
<details class="check"><summary>Why is BatchNorm handled specially in QAT for CNNs?</summary>
<p>The deployed model folds BN into the conv weights, so the quantized weight must be the folded one; but BN in training mode uses batch statistics that change every step. QAT simulates the folding with batch statistics, corrects the output, and freezes BN to running statistics late in training so the folded weights stabilise.</p></details>
<details class="check"><summary>What did ParetoQ find changes between 3-bit and 2-bit QAT?</summary>
<p>A learning transition: at ≥ 3 bits the QAT model stays close to the pre-trained weights (compensation), while at ≤ 2 bits it learns substantially different representations (reconstruction), needing more training and a different quantizer design.</p></details>
<details class="check"><summary>Why does stochastic rounding matter for low-precision training but not for inference?</summary>
<p>Training accumulates many small updates; with round-to-nearest, updates smaller than half a grid step are lost every time (bias), so weights stop moving. Stochastic rounding is unbiased in expectation, so small updates accumulate correctly. Inference performs no accumulation of updates, and deterministic rounding gives lower error per value.</p></details>
<details class="check"><summary>Why is the ℓ1 norm, not the ℓ2 norm, the right quantity to bound an accumulator?</summary>
<p>The worst-case input sets every activation to its maximum where the weight is positive and to zero elsewhere (or the reverse). The sum is then at most the maximum activation times the sum of absolute weights, which is the ℓ1 norm. ℓ2 gives a typical size, not a guarantee.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Estimating or Propagating Gradients Through Stochastic Neurons | Bengio, Léonard & Courville, 2013 | [arXiv:1308.3432](https://arxiv.org/abs/1308.3432) | Straight-through estimator |
| Quantization and Training of Neural Networks for Integer-Arithmetic-Only Inference | Jacob et al., CVPR 2018 | [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | QAT with BN folding |
| Quantizing deep convolutional networks for efficient inference: A whitepaper | Krishnamoorthi, 2018 | [arXiv:1806.08342](https://arxiv.org/abs/1806.08342) | QAT practice, freezing BN |
| Overcoming Oscillations in Quantization-Aware Training | Nagel et al., ICML 2022 | [arXiv:2203.11086](https://arxiv.org/abs/2203.11086) | Weight oscillation |
| Learned Step Size Quantization | Esser et al., ICLR 2020 | [arXiv:1902.08153](https://arxiv.org/abs/1902.08153) | LSQ |
| LSQ+ | Bhalgat et al., CVPRW 2020 | [arXiv:2004.09576](https://arxiv.org/abs/2004.09576) | Learnable offset |
| PACT | Choi et al., 2018 | [arXiv:1805.06085](https://arxiv.org/abs/1805.06085) | Learned activation clipping |
| LLM-QAT | Liu et al., 2023 | [arXiv:2305.17888](https://arxiv.org/abs/2305.17888) | Data-free QAT for LLMs |
| EfficientQAT | Chen et al., 2024 | [arXiv:2407.11062](https://arxiv.org/abs/2407.11062) | Block-AP + E2E-QP |
| ParetoQ | Liu et al., 2025 | [arXiv:2502.02631](https://arxiv.org/abs/2502.02631) | Low-bit scaling laws |
| The Era of 1-bit LLMs (BitNet b1.58) | Ma et al., 2024 | [arXiv:2402.17764](https://arxiv.org/abs/2402.17764) | Ternary training |
| BitNet b1.58 2B4T Technical Report | Microsoft, 2025 | [arXiv:2504.12285](https://arxiv.org/abs/2504.12285) | Open 2 B ternary model |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | Fine-grained FP8 training |
| Quartet: Native FP4 Training Can Be Optimal | Castro et al., 2025 | [arXiv:2505.14669](https://arxiv.org/abs/2505.14669) | MXFP4 training |
| torchao QAT | PyTorch | [docs](https://docs.pytorch.org/ao/stable/) | QAT API |
| Additive Powers-of-Two Quantization | Li et al., ICLR 2020 | [arXiv:1909.13144](https://arxiv.org/abs/1909.13144) | APoT levels |
| A2Q: Accumulator-Aware Quantization | Colbert et al., ICCV 2023 | [arXiv:2308.13504](https://arxiv.org/abs/2308.13504) | Overflow guarantee through the ℓ1 norm |
| XNOR-Net | Rastegari et al., ECCV 2016 | [arXiv:1603.05279](https://arxiv.org/abs/1603.05279) | Binary weights and activations |
| Rotated Binary Neural Network (RBNN) | Lin et al., NeurIPS 2020 | [arXiv:2009.13055](https://arxiv.org/abs/2009.13055) | Rotating weights before binarization |
| ReActNet | Liu et al., ECCV 2020 | [arXiv:2003.03488](https://arxiv.org/abs/2003.03488) | Learned shifts, 69.4 % top-1 |

---

**Next:** [Chapter 11 — Knowledge Distillation & QAD](11_distillation.md) — the recovery step behind almost every compressed model: learn from the original, not from the labels.

[← Back to Contents](./README.md)
