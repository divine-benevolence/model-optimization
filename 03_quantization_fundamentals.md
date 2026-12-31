---
title: "Quantization Fundamentals"
description: "The affine map, rounding and clipping error, 6 dB per bit, symmetric vs asymmetric, per-tensor/channel/group granularity, static vs dynamic, weight-only vs W+A, uniform vs non-uniform, fake-quant vs integer-only arithmetic, and PTQ vs QAT — with integer GEMM and requantization code."
techniques: []
related:
  - { id: langmod-quant, why: "The same ideas worked through on transformer tensors." }
  - { id: quantization, why: "The companion quantization guide." }
  - { id: math, why: "Rounding, expectations and the uniform-noise model." }
---

[← Back to Contents](./README.md)

# Quantization Fundamentals

> **The one-sentence version:** Quantization replaces each real number with the nearest point on a small grid defined by a scale and a zero-point; everything else — calibration, GPTQ, rotations, QAT — is about choosing that grid, those roundings, and those tensors so the network barely notices.

This chapter defines the vocabulary every later chapter uses. It is also the substrate’s second row in the [Table](atlas.html): eight schemes that are properties of a quantizer rather than techniques in their own right.

## The affine map

A uniform quantizer with $b$ bits maps a real $x$ to an integer $q$ and back:

$$q = \operatorname{clamp}\!\Big(\operatorname{round}\big(\tfrac{x}{s}\big) + z,\ q_{\min},\ q_{\max}\Big), \qquad \hat x = s\,(q - z).$$

The **scale** $s$ is the grid spacing, the **zero-point** $z$ is the integer that represents real zero, and $[q_{\min}, q_{\max}]$ is the integer range ($[-2^{b-1}, 2^{b-1}-1]$ signed, $[0, 2^b - 1]$ unsigned). Given a real range $[\alpha, \beta]$ to cover:

$$s = \frac{\beta - \alpha}{q_{\max} - q_{\min}}, \qquad z = q_{\min} - \operatorname{round}\!\Big(\frac{\alpha}{s}\Big).$$

Rounding $z$ to an integer guarantees that real 0 is represented *exactly* — essential for zero padding, ReLU outputs and masked positions, which would otherwise all pick up a small bias.

<figure class="plate">
<div class="fig" data-fig="affine"><noscript>Symmetric 4-bit quantization of data in [−2, 2.4] uses levels −7…7 over ±2.4 and wastes the codes below −2; asymmetric uses 0…15 over [−0.6, 2.4] and every code lands on data.</noscript></div>
<figcaption>The same data quantized symmetrically and asymmetrically at 4 bits. Symmetric grids are centred on zero and waste codes when the data is skewed; asymmetric grids follow the data.</figcaption>
</figure>

## Two kinds of error

A quantizer makes two errors. **Rounding error** inside the range is at most $s/2$ and, for values that are not aligned with the grid, behaves like uniform noise with variance $s^2/12$. **Clipping error** outside the range is $\vert x\vert- \beta$ and is unbounded. Widening the range shrinks clipping but grows $s$ and therefore rounding; calibration (Chapter 4) is the art of balancing them.

Under the uniform-noise model, each extra bit halves $s$ and quarters the noise power: **6.02 dB of signal-to-quantization-noise ratio (SQNR) per bit**. For a full-scale sine wave the classic result is $\text{SQNR} = 6.02\,b + 1.76$ dB; for Gaussian data the offset depends on where you clip.

```python
import numpy as np
rng = np.random.default_rng(0)

def fake_quant(x, lo, hi, bits):
    s = (hi - lo) / (2 ** bits - 1)
    z = np.round(-lo / s)
    q = np.clip(np.round(x / s) + z, 0, 2 ** bits - 1)
    return s * (q - z)

sqnr = lambda x, y: 10 * np.log10((x ** 2).mean() / ((x - y) ** 2).mean())
sine = np.sin(np.linspace(0, 200 * np.pi, 1_000_003))
gauss = rng.standard_normal(1_000_000)
print("bits | sine SQNR (theory 6.02b+1.76) | Gaussian, clip at ±max | Gaussian, clip at ±3σ")
for b in (2, 4, 6, 8):
    print(f"{b:4d} | {sqnr(sine, fake_quant(sine, -1, 1, b)):7.2f} dB ({6.02*b+1.76:5.2f})"
          f"      | {sqnr(gauss, fake_quant(gauss, gauss.min(), gauss.max(), b)):7.2f} dB"
          f"           | {sqnr(gauss, fake_quant(gauss, -3, 3, b)):7.2f} dB")
```

```text
bits | sine SQNR (theory 6.02b+1.76) | Gaussian, clip at ±max | Gaussian, clip at ±3σ
   2 |   10.18 dB (13.80)      |    1.64 dB           |    4.79 dB
   4 |   24.74 dB (25.84)      |   14.84 dB           |   18.60 dB
   6 |   37.47 dB (37.88)      |   27.31 dB           |   29.32 dB
   8 |   49.75 dB (49.92)      |   39.45 dB           |   33.41 dB
```

Three things to notice. The 6 dB-per-bit law holds once there are enough levels for rounding to look like noise (at 2 bits it does not). For Gaussian data, *clipping* at ±3σ buys 3–4 dB at 2–6 bits — the extreme values are rare, so giving them up costs less than the resolution it buys for everyone else. And at 8 bits the same clip *costs* 6 dB: the grid is now fine enough that the clipped tail dominates the error. The best clip depends on the bit-width — the central fact of Chapter 4.

## Symmetric vs asymmetric

**Symmetric** quantization fixes $z = 0$ and uses a range $[-\max\vert x\vert, \max\vert x\vert]$. It is cheap — the zero-point disappears from the arithmetic — and is the right choice for weights, which are roughly zero-centred. **Asymmetric** (affine) quantization lets $z$ float so that skewed tensors — post-ReLU or post-GELU activations, softmax outputs — use every code.

The cost of a zero-point shows up in the integer matrix multiply. With $X \approx s_x(Q_x - z_x)$ and $W \approx s_w(Q_w - z_w)$:

$$XW \approx s_x s_w\Big(\underbrace{Q_xQ_w}_{\text{INT8 GEMM}} - z_w\!\!\underbrace{\textstyle\sum_k Q_x}_{\text{row sums}} - z_x\!\!\underbrace{\textstyle\sum_k Q_w}_{\text{precomputed}} + K z_x z_w\Big).$$

An activation zero-point costs a precomputable correction; a *weight* zero-point needs the row sums of every activation at run time. Hence the near-universal convention: **symmetric weights, asymmetric (or symmetric) activations**.

```python
import numpy as np
rng = np.random.default_rng(1)
M, K, N = 4, 64, 3
Z = rng.standard_normal((M, K))
X = Z * 0.5 * (1 + np.tanh(0.79788456 * (Z + 0.044715 * Z ** 3))) * 2.0   # post-GELU: skewed, min ~ -0.34
W = rng.standard_normal((K, N)) * 0.1

def qparams(lo, hi, bits, sym):
    if sym:
        s = max(abs(lo), abs(hi)) / (2 ** (bits - 1) - 1); return s, 0, -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1
    s = (hi - lo) / (2 ** bits - 1); return s, int(np.round(-lo / s)), 0, 2 ** bits - 1

sx, zx, lx, hx = qparams(X.min(), X.max(), 8, sym=False)      # asymmetric activations (uint8)
sw, zw, lw, hw = qparams(W.min(), W.max(), 8, sym=True)       # symmetric weights (int8)
Qx = np.clip(np.round(X / sx) + zx, lx, hx).astype(np.int64)
Qw = np.clip(np.round(W / sw) + zw, lw, hw).astype(np.int64)

acc = Qx @ Qw - zx * Qw.sum(0, keepdims=True)                   # INT32 accumulate + one correction
Y_int = sx * sw * acc
print("activation zero-point:", zx, " weight zero-point:", zw)
print("max |Y_int - X@W|  :", np.abs(Y_int - X @ W).max().round(5))
print("max |Y_int - Xq@Wq|:", np.abs(Y_int - (sx * (Qx - zx)) @ (sw * Qw)).max())
print("largest |accumulator|:", np.abs(acc).max(), "< 2^31")
```

```text
activation zero-point: 14  weight zero-point: 0
max |Y_int - X@W|  : 0.01778
max |Y_int - Xq@Wq|: 4.440892098500626e-16
largest |accumulator|: 39526 < 2^31
```

The integer path reproduces the fake-quantized float computation *exactly* (zero difference, up to float rounding of the final scale); all the error versus FP32 comes from rounding the inputs, none from the arithmetic.

## Granularity

How many values share one scale? The finer the granularity, the better each scale fits its values — and the more scales you must store and apply.

<figure class="plate">
<div class="fig" data-fig="gran"><noscript>Per-tensor: one scale. Per-channel: one per output row. Per-group: one per group of inputs within each row.</noscript></div>
<figcaption>Granularity on a 6×8 weight. Colour marks values that share a scale.</figcaption>
</figure>

- **Per-tensor**: one scale. Cheapest; fails when channels have different ranges (depthwise convolutions, LLM activations with outlier channels).
- **Per-channel** (per output channel for weights): one scale per row of $W$. Free at inference — the scale folds into the output — and the default for INT8 weights.
- **Per-token** (for activations): one scale per row of $X$, computed dynamically. Handles tokens with very different norms.
- **Per-group / per-block**: one scale per $g$ consecutive input elements (g = 16, 32, 64, 128). Required below 8 bits; NVFP4 (g = 16) and MXFP4 (g = 32) bake it into the format.

Per-channel scales cannot fix **input channels** that are loud in every row — the per-row scale is set by the loud column and everyone else in the row pays. Only groups along the input dimension, or the transforms of Chapter 8, fix that.

<div class="lab" data-lab="gran" id="lab-gran"><noscript>Interactive lab: SQNR and bits per weight for per-tensor, per-channel and per-group quantization of a weight matrix whose rows have different scales and some columns carry outliers.</noscript></div>

Group scales cost bits. A 16-bit scale per 128 weights adds 0.125 bits per weight; per 32 adds 0.5. Count them when you compare formats:

<div class="lab" data-lab="bpw" id="lab-bpw"><noscript>Interactive lab: effective bits per weight and model size for BF16, FP8, INT8, Q8_0, MXFP8, INT4 g128/g32, Q4_K, NVFP4, MXFP4, INT3 and ternary.</noscript></div>

<details class="walk" id="walk-granularity" data-walk="calib/granularity"><summary>Per tensor, per channel, per group: how many scales one weight gets</summary></details>

## Static vs dynamic

**Static** activation scales are fixed at calibration time and baked into the graph: no run-time cost, but the scale must cover every input the model will ever see. **Dynamic** scales are computed from each tensor (or each token) at run time: they adapt to outlier tokens at the price of a max-reduction before every quantized matmul. LLM serving uses dynamic per-token FP8 or INT8 activations almost everywhere; NPUs and microcontrollers use static scales because they cannot afford — or do not support — the reduction.

```python
import numpy as np
rng = np.random.default_rng(2)
T, D = 256, 512
X = rng.standard_normal((T, D))
X[rng.choice(T, 4, replace=False)] *= 30            # a few loud tokens (e.g. BOS / delimiter tokens)

def q8_sym(x, s): return np.clip(np.round(x / s), -127, 127) * s
sq = lambda a, b: 10 * np.log10((a ** 2).sum() / ((a - b) ** 2).sum())
static = q8_sym(X, np.abs(X).max() / 127)                                   # one calibrated scale
dyn = q8_sym(X, np.abs(X).max(1, keepdims=True) / 127)                      # one scale per token
quiet = np.abs(X).max(1) < 10
print(f"static per-tensor  : {sq(X, static):5.1f} dB overall, {sq(X[quiet], static[quiet]):5.1f} dB on ordinary tokens")
print(f"dynamic per-token  : {sq(X, dyn):5.1f} dB overall, {sq(X[quiet], dyn[quiet]):5.1f} dB on ordinary tokens")
```

```text
static per-tensor  :  23.8 dB overall,  12.1 dB on ordinary tokens
dynamic per-token  :  42.1 dB overall,  42.6 dB on ordinary tokens
```

<details class="walk" id="walk-dynamic" data-walk="calib/dynamic"><summary>Dynamic quantization: the scale is measured while the model runs</summary></details>

## Weight-only vs weight-and-activation

**Weight-only** quantization (W4A16, W8A16) stores weights in low precision and dequantizes them inside the matmul kernel, which still computes in BF16/FP16. It cuts bytes, not FLOPs: a big win when the workload is memory-bound (LLM decode), little when it is compute-bound (prefill, large batch). **Weight-and-activation** quantization (W8A8, W4A8, W4A4) feeds low-precision operands to low-precision math units — INT8 or FP8 or FP4 tensor cores — and so also cuts compute, at the price of quantizing activations, which have outliers weights do not.

| Scheme | What shrinks | Needs | Typical use (2026) |
|---|---|---|---|
| W4A16 | weight bytes | dequant-in-kernel (Marlin, Machete, ExLlama) | local LLM inference, batch-1 latency |
| W8A8 INT8 / FP8 | bytes and math | INT8/FP8 tensor cores, activation calibration | Hopper/MI300 serving, CPUs (VNNI/AMX), NPUs |
| W4A8 | bytes (weights), math at 8-bit | mixed-input kernels (QServe) | memory-bound serving on Hopper |
| W4A4 FP4 | bytes and math | FP4 tensor cores (Blackwell, MI350) | throughput serving on Blackwell |

## Uniform vs non-uniform

Uniform grids are what integer and float multipliers consume directly. **Non-uniform** grids put levels where the values are: **logarithmic / power-of-two** levels (multiplies become shifts; Chapter 2), **quantile** levels (NF4), **learned codebooks** (k-means palettes, Chapter 15; vector quantization with lattice or additive codebooks, Chapter 7). A non-uniform grid usually needs a lookup before the multiply, so it is a storage format on GPUs and a compute format only on hardware built for it — the Apple Neural Engine’s palettized weights, LUT-based FPGA arithmetic, or CPU kernels that replace multiplies with table lookups (T-MAC).

## Fake-quant and integer-only inference

During development, quantization is **simulated**: a *quantize → dequantize* (QDQ) pair is inserted on each tensor, so the graph stays in floating point but every value is snapped to its grid. QDQ graphs are what PTQ calibrates, what QAT trains through (Chapter 10), and what deployment compilers — TensorRT, ONNX Runtime, OpenVINO, QNN — pattern-match into real low-precision kernels.

**Integer-only inference** (Jacob et al., 2018) removes floating point from the device entirely. The INT32 accumulator of an INT8 matmul must be rescaled to the next layer’s INT8 grid by $M = s_x s_w / s_y$, a real number in $(0, 1)$. It is represented as a 31-bit fixed-point multiplier $M_0 \in [2^{30}, 2^{31})$ and a right shift $n$, so that $M \approx M_0 \cdot 2^{-31-n}$ — one integer multiply, one rounding shift, a zero-point add and a clamp:

<figure class="algo" data-intro="Integer-only inference for one quantized linear layer, as in TFLite / gemmlowp. Step through to see where each scale ends up.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Integer-only linear layer with requantization</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>uint8 Q_x (zero-point z_x), int8 Q_w (per-channel scales s_w), int32 bias, scales s_x, s_y, zero-point z_y</div>
<ol class="algo-lines">
<li data-note="Offline: fold everything that is constant. The bias is pre-quantized to scale s_x·s_w so it can be added to the INT32 accumulator directly, and the activation zero-point correction (−zx · column sums of Q_w) is folded into it.">bias' ← bias − z_x · Σ_k Q_w[k, :] <i>▷ offline</i></li>
<li data-note="Offline: the real-valued rescale M = s_x·s_w/s_y is always below 1 for sensible scales. Normalise it into [0.5, 1) times a power of two.">M ← s_x · s_w / s_y ;  (M₀, n) ← normalise(M) <i>▷ M ≈ $M_0\cdot 2^{-31-n}$</i></li>
<li data-note="The core: an 8-bit × 8-bit dot product with 32-bit accumulation. This is what the tensor core, DSP or NPU MAC array executes.">acc ← Q_x · Q_w + bias' <span class="sh">int32</span></li>
<li data-note="Fixed-point multiply: take the high 32 bits of the 64-bit product acc·M₀ with rounding (SaturatingRoundingDoublingHighMul in gemmlowp).">t ← round_high_mul(acc, M₀) <span class="sh">int32</span></li>
<li data-note="Rounding arithmetic right shift by n completes the multiplication by M.">t ← round_shift_right(t, n)</li>
<li data-note="Re-centre on the output zero-point, then clamp. A fused ReLU is just a tighter clamp: [z_y, 255].">Q_y ← clamp(t + z_y, 0, 255) <span class="sh">uint8</span></li>
</ol>
<div class="algo-sig"><b>out</b>uint8 Q_y on the next layer’s grid — no floating point executed</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

```python
import numpy as np
rng = np.random.default_rng(3)

def quantize_multiplier(M):                    # M in (0, 1): M ~= M0 * 2^(-31-n)
    n = 0
    while M < 0.5: M *= 2; n += 1
    M0 = int(round(M * (1 << 31)))
    if M0 == 1 << 31: M0 //= 2; n -= 1
    return M0, n

def requant(acc, M0, n, zy):
    prod = acc.astype(np.int64) * M0
    t = (prod + (1 << 30)) >> 31               # rounding high multiply
    t = (t + (1 << (n - 1))) >> n if n > 0 else t
    return np.clip(t + zy, 0, 255)

sx, sw, sy, zy = 0.02, 0.003, 0.05, 10
acc = rng.integers(-20000, 20000, size=100_000)
M = sx * sw / sy; M0, n = quantize_multiplier(M)
q_int = requant(acc, M0, n, zy)
q_ref = np.clip(np.round(acc * M) + zy, 0, 255)
print(f"M = {M:.6g}  ->  M0 = {M0}, n = {n},  M0*2^-(31+n) = {M0 / 2**(31+n):.10g}")
print("outputs that differ from float rounding:", int((q_int != q_ref).sum()), "of", acc.size,
      "| max difference:", int(np.abs(q_int - q_ref).max()), "LSB")
```

```text
M = 0.0012  ->  M0 = 1319413953, n = 9,  M0*2^-(31+n) = 0.0012
outputs that differ from float rounding: 72 of 100000 | max difference: 1 LSB
```

<details class="walk" id="walk-intconv" data-walk="calib/intconv"><summary>PTQ end to end: one convolution executed with integers only</summary></details>

## PTQ vs QAT

**Post-training quantization** (PTQ) takes a trained model and a small calibration set — or no data at all — and chooses scales, zero-points and sometimes roundings, without gradient training of the weights. Minutes to hours; the default. **Quantization-aware training** (QAT) trains with QDQ in the forward pass so the weights adapt to the grid. GPU-days; needed when PTQ loses too much — small models, low bit-widths, quantized activations at 4 bits and below.

| | PTQ | QAT |
|---|---|---|
| Data | 0–1 k samples | the training distribution (or a teacher, for QAD) |
| Compute | minutes–hours | 1–10 % of the original training |
| Accuracy at 8 bits | ≈ lossless | ≈ lossless |
| Accuracy at 4 bits | small–moderate loss (method-dependent) | near-lossless with enough steps |
| Below 3 bits | large loss except vector/trellis codes | the only route to good quality |
| Chapters | 4–9 | 10–11 |

Mixed precision — different formats for different layers — is orthogonal to both and gets its own chapter (9).

<div class="callout ponder"><span class="ct">Open question</span>
<p>The uniform-noise model assumes rounding errors are independent of the signal and of each other. At 2–3 bits they are neither — which is exactly where GPTQ-style error feedback and vector quantization win. Is there a clean theory of low-bit quantization error for neural networks that replaces “6 dB per bit”?</p>
</div>

## Key Takeaways

- A quantizer is a scale, a zero-point and an integer range; real zero must map exactly to an integer.
- Error = rounding (≈ s²/12, 6.02 dB per bit) + clipping (unbounded); calibration balances them.
- Symmetric weights, asymmetric or symmetric activations: weight zero-points cost run-time row sums.
- Finer granularity fits better and costs metadata; count scale bits in bits per weight.
- Weight-only quantization cuts bytes; W+A quantization also cuts math, if the hardware has the units.
- Integer-only inference needs only an INT32 accumulator, a fixed-point multiplier and a shift per layer.

## Check Yourself

<details class="check"><summary>Data spans [−0.3, 5.7]. What are s and z for asymmetric uint8, and what real value does q = 0 represent?</summary>
<p>s = 6.0/255 ≈ 0.02353; z = round(0.3/0.02353) = round(12.75) = 13. q = 0 represents s·(0 − 13) ≈ −0.306, slightly below the data minimum because z was rounded.</p></details>
<details class="check"><summary>Why do weight zero-points cost more than activation zero-points in an integer GEMM?</summary>
<p>The term $z_w\sum_k Q_x$ depends on the activation row sums, which change with every input and must be computed at run time; $z_x\sum_k Q_w$ depends only on weights and is folded into the bias offline.</p></details>
<details class="check"><summary>A 4096×4096 weight is quantized to INT4 with an FP16 scale per group of 64 along the input. How many bits per weight is that, and how many scales?</summary>
<p>4 + 16/64 = 4.25 bits per weight; 4096 × 4096/64 = 262 144 scales.</p></details>
<details class="check"><summary>When does weight-only W4A16 give almost no speed-up?</summary>
<p>When the matmuls are compute-bound — long-prompt prefill, large-batch decode, vision models — because the kernel still multiplies in BF16. It also gives none when the time is elsewhere (attention over a long KV cache, sampling, host overhead).</p></details>
<details class="check"><summary>Why is requantization done with an integer multiplier and a shift instead of a float multiply?</summary>
<p>Many NPUs, DSPs and microcontrollers have no (or slow) floating point; $M_0\cdot 2^{-31-n}$ reproduces the real rescale to within 1 LSB using one 32×32→64-bit multiply and shifts, keeping the whole layer in integer arithmetic.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference | Jacob et al., CVPR 2018 | [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | Affine scheme, zero-point algebra, requantization |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | Terminology, granularity, PTQ vs QAT |
| A Survey of Quantization Methods for Efficient Neural Network Inference | Gholami et al., 2021 | [arXiv:2103.13630](https://arxiv.org/abs/2103.13630) | Taxonomy |
| Integer Quantization for Deep Learning Inference | Wu et al. (NVIDIA), 2020 | [arXiv:2004.09602](https://arxiv.org/abs/2004.09602) | Static/dynamic, per-channel practice |
| gemmlowp | Google | [github](https://github.com/google/gemmlowp) | Fixed-point requantization |
| T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment | Wei et al., 2024 | [arXiv:2407.00088](https://arxiv.org/abs/2407.00088) | LUT-based low-bit GEMV |

---

**Next:** [Chapter 4 — Calibration & Range Estimation](04_calibration.md) — how to choose the range [α, β] that sets the scale: min–max, percentiles, KL, MSE, ACIQ and the outlier-aware variants.

[← Back to Contents](./README.md)
