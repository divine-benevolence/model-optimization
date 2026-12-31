---
title: "Number Formats"
description: "FP32 to FP4, integers, block floating point, OCP MX, NVFP4, NF4, binary/ternary, posits and logarithmic numbers: what each can represent, how much it costs, where the hardware supports it — with runnable code for two-level block scaling."
techniques: []
related:
  - { id: langmod-dtypes, why: "The same formats from the LLM side, with ml_dtypes walkthroughs." }
  - { id: chips, why: "How multipliers and adders for each format are built in silicon." }
  - { id: nvidia, why: "Which NVIDIA generation added which tensor-core format." }
---

[← Back to Contents](./README.md)

# Number Formats

> **The one-sentence version:** A b-bit format is a choice of which 2ᵇ real numbers you can name; integers spread them evenly, floats spread them geometrically, and block-scaled formats rent a shared exponent so that 4 bits per value can still follow a tensor’s scale.

Every technique in this atlas ends the same way: numbers are stored, moved and multiplied in some format. Before calibrating a range or learning a rounding, you need to know what the target format *can* represent — where its levels are, how far apart they are, and what happens at the edges. This chapter is the substrate under the Table of Techniques: the twelve formats in its bottom row.

## Codes and values

A format is a function from codes (bit patterns) to real numbers. With $b$ bits there are $2^b$ codes, and every design decision is about *where to put them*.

- **Integers** put them at equal spacing: the absolute error is constant across the range, so small values have large relative error.
- **Floating point** splits the bits into an exponent $e$ and a mantissa $m$: each power-of-two interval (a *binade*) holds $2^m$ evenly spaced values, so the relative error is roughly constant ($\approx 2^{-m-1}$) while the dynamic range grows exponentially with $e$.
- **Lookup formats** (NF4, palettes, codebooks) put them wherever you like, at the price of a table lookup to decode.
- **Block-scaled formats** keep a tiny per-element code and share a scale across a block, so the effective grid moves with the data.

<figure class="plate">
<div class="plate-title">Bit layouts</div>
<div class="bitrow"><span class="bn">FP32</span><span class="bits"><i class="s">s</i></span><span class="bits"><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i></span><span class="bits"><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m">…</i><i class="m"></i></span><span>1 · 8 · 23</span></div>
<div class="bitrow"><span class="bn">TF32</span><span class="bits"><i class="s">s</i></span><span class="bits"><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i></span><span class="bits"><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i></span><span>1 · 8 · 10 (19 bits inside tensor cores)</span></div>
<div class="bitrow"><span class="bn">BF16</span><span class="bits"><i class="s">s</i></span><span class="bits"><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i></span><span class="bits"><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i></span><span>1 · 8 · 7</span></div>
<div class="bitrow"><span class="bn">FP16</span><span class="bits"><i class="s">s</i></span><span class="bits"><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i></span><span class="bits"><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i></span><span>1 · 5 · 10</span></div>
<div class="bitrow"><span class="bn">FP8 E4M3</span><span class="bits"><i class="s">s</i></span><span class="bits"><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i></span><span class="bits"><i class="m"></i><i class="m"></i><i class="m"></i></span><span>1 · 4 · 3 · max 448</span></div>
<div class="bitrow"><span class="bn">FP8 E5M2</span><span class="bits"><i class="s">s</i></span><span class="bits"><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i></span><span class="bits"><i class="m"></i><i class="m"></i></span><span>1 · 5 · 2 · max 57 344</span></div>
<div class="bitrow"><span class="bn">FP6 E2M3</span><span class="bits"><i class="s">s</i></span><span class="bits"><i class="e"></i><i class="e"></i></span><span class="bits"><i class="m"></i><i class="m"></i><i class="m"></i></span><span>1 · 2 · 3 · max 7.5</span></div>
<div class="bitrow"><span class="bn">FP4 E2M1</span><span class="bits"><i class="s">s</i></span><span class="bits"><i class="e"></i><i class="e"></i></span><span class="bits"><i class="m"></i></span><span>1 · 2 · 1 · max 6</span></div>
<div class="bitrow"><span class="bn">NVFP4 block</span><span class="bits"><i class="x">E4</i><i class="x">M3</i></span><span class="bits gap"><i class="v">4</i><i class="v">4</i><i class="v">4</i><i class="v">4</i><i class="v">…</i><i class="v">4</i></span><span>FP8 scale + 16 × E2M1</span></div>
<div class="bitrow"><span class="bn">MXFP4 block</span><span class="bits"><i class="x">E8</i><i class="x">M0</i></span><span class="bits gap"><i class="v">4</i><i class="v">4</i><i class="v">4</i><i class="v">4</i><i class="v">…</i><i class="v">4</i></span><span>power-of-two scale + 32 × E2M1</span></div>
<div class="bitrow"><span class="bn">INT8</span><span class="bits"><i class="s">s</i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i></span><span>two’s complement, −128…127</span></div>
<div class="bitlegend"><span class="s">sign</span><span class="e">exponent</span><span class="m">mantissa / magnitude</span><span class="x">shared scale</span><span class="v">element code</span></div>
<figcaption>Bit layouts of the formats in this chapter. Cells are bits; block formats show the shared scale followed by the per-element codes it governs.</figcaption>
</figure>

## FP32 and TF32

IEEE-754 single precision (1 sign, 8 exponent, 23 mantissa bits) is the reference: 7 significant decimal digits over ±3.4 × 10³⁸. Nobody serves large models in FP32 any more, but it remains the format of **master weights, optimizer states, reductions and softmax statistics** during training. **TF32** is NVIDIA’s internal tensor-core format since Ampere: FP32 range, a 10-bit mantissa, used transparently for FP32 matmuls when `torch.backends.cuda.matmul.allow_tf32` is enabled.

## FP16 and BF16

**FP16** (1·5·10) has more precision but a range of only ±65 504, so FP16 training needs **loss scaling** to keep small gradients from flushing to zero. **BF16** (1·8·7) keeps FP32’s exponent and drops mantissa bits: no loss scaling, three significant digits. BF16 is the default for training and the reference precision every quantized model is compared against.

```python
import numpy as np, ml_dtypes as md

for name, dt in [("float16", np.float16), ("bfloat16", md.bfloat16)]:
    fi = md.finfo(dt)
    print(f"{name:9s} max {float(fi.max):>12.6g}  tiny {float(fi.tiny):.3g}  eps {float(fi.eps):.3g}")
print("70000 ->", np.float16(70000.0), "(FP16)  ", md.bfloat16(70000.0), "(BF16)")
print("1 + 1/256 ->", np.float16(1 + 1/256), "(FP16)  ", md.bfloat16(1 + 1/256), "(BF16)")
```

```text
float16   max        65504  tiny 6.1e-05  eps 0.000977
bfloat16  max  3.38953e+38  tiny 1.18e-38  eps 0.00781
70000 -> inf (FP16)   70144 (BF16)
1 + 1/256 -> 1.004 (FP16)   1 (BF16)
```

## FP8

Two 8-bit floats, standardised by NVIDIA, Arm and Intel (Micikevicius et al., 2022) and adopted by the OCP: **E4M3** — 4 exponent, 3 mantissa bits, no infinities, a single NaN pattern per sign, maximum **448** — for weights and activations; **E5M2** — IEEE-like, maximum **57 344** — for gradients, which need range more than precision. FP8 matmuls run at twice the BF16 rate on Hopper, Ada, Blackwell and MI300-class GPUs.

<aside class="side"><span class="sk">esoteric</span>AMD’s MI300 implemented the <code>FNUZ</code> variants (E4M3FNUZ, E5M2FNUZ: no negative zero, exponent bias one higher, max 240 for E4M3FNUZ). MI350 moved to the OCP variants. Checkpoints scaled for one do not transfer bit-exactly to the other.</aside>

With per-tensor or per-channel scaling, FP8 weights and per-token dynamic FP8 activations are close to lossless for nearly every LLM — which is why FP8 W8A8 is the default on Hopper (Chapter 8).

<details class="walk" id="walk-fp8" data-walk="qat/fp8"><summary>Casting to FP8 (E4M3): sign, exponent, mantissa</summary></details>

## FP6 and FP4

Below 8 bits the exponent/mantissa split is a real decision. The OCP MX specification defines **FP6 E3M2** (max 28) and **FP6 E2M3** (max 7.5), and **FP4 E2M1**, whose sixteen codes name only

$$\pm\{0,\ 0.5,\ 1,\ 1.5,\ 2,\ 3,\ 4,\ 6\}.$$

On its own that is useless for neural-network tensors. FP4 only works with a **scale per small block** — which is what MXFP4 and NVFP4 add.

```python
import numpy as np, ml_dtypes as md

for name, dt in [("float8_e4m3fn", md.float8_e4m3fn), ("float8_e5m2", md.float8_e5m2),
                 ("float6_e2m3fn", md.float6_e2m3fn), ("float6_e3m2fn", md.float6_e3m2fn),
                 ("float4_e2m1fn", md.float4_e2m1fn)]:
    fi = md.finfo(dt)
    codes = np.arange(2 ** fi.bits, dtype=np.uint8).view(dt)          # every bit pattern
    vals = np.unique(codes.astype(np.float32)); vals = vals[np.isfinite(vals)]
    print(f"{name:14s} bits {fi.bits}  max {float(fi.max):>7g}  min normal {float(fi.smallest_normal):<9g}"
          f" distinct finite values {len(vals)}")
print("E2M1 magnitudes:", sorted({abs(float(v)) for v in np.arange(-8, 8, 0.25).astype(md.float4_e2m1fn)}))
```

```text
float8_e4m3fn  bits 8  max     448  min normal 0.015625  distinct finite values 253
float8_e5m2    bits 8  max   57344  min normal 6.10352e-05 distinct finite values 247
float6_e2m3fn  bits 6  max     7.5  min normal 1         distinct finite values 63
float6_e3m2fn  bits 6  max      28  min normal 0.25      distinct finite values 63
float4_e2m1fn  bits 4  max       6  min normal 1         distinct finite values 15
E2M1 magnitudes: [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
```

<div class="lab" data-lab="formats" id="lab-formats"><noscript>Interactive lab: every representable value of INT4, FP4, NF4, FP6, FP8, posits and a 4-bit log format plotted on a number line, linear or logarithmic.</noscript></div>

## MX formats

The **OCP Microscaling (MX) specification v1.0** (2023; AMD, Arm, Intel, Meta, Microsoft, NVIDIA, Qualcomm) defines block-scaled formats with a block of **k = 32** elements sharing one **E8M0** scale — an 8-bit power of two, $2^{e-127}$:

| Format | Element | Bits per value | Notes |
|---|---|---|---|
| MXFP8 | E4M3 or E5M2 | 8.25 | Training-grade 8-bit; Blackwell, MI350 |
| MXFP6 | E3M2 or E2M3 | 6.25 | Native on Blackwell and MI355X tensor cores |
| MXFP4 | E2M1 | 4.25 | Native on Blackwell and MI350-class |
| MXINT8 | INT8 | 8.25 | Shared-exponent integers |

A power-of-two scale is cheap — the hardware just adds exponents — but coarse: the block maximum can land anywhere in an octave, so on average a power-of-two scale leaves part of the E2M1 range unused. The scale is rounded *up* so the block maximum never overflows.

## NVFP4

NVIDIA’s Blackwell format uses the same E2M1 elements with two changes: blocks of **16** instead of 32, and an **FP8 E4M3** scale instead of a power of two, plus one FP32 scale per tensor so that the block scales fit E4M3’s range:

$$x \approx \underbrace{q}_{\text{E2M1}}\ \cdot\ \underbrace{s_b}_{\text{E4M3, per 16}}\ \cdot\ \underbrace{s_t}_{\text{FP32, per tensor}},\qquad s_t = \frac{\max|X|}{6\cdot 448},\quad s_b = \operatorname{rn}_{\text{E4M3}}\!\left(\frac{\max_{\text{block}}|x|}{6\, s_t}\right).$$

That costs 4.5 bits per value instead of 4.25, and buys a scale that tracks each block’s maximum to within E4M3’s 3-bit mantissa rather than a factor of up to two.

<figure class="plate">
<div class="fig" data-fig="mxblock"><noscript>MXFP4: one power-of-two scale per 32 FP4 values. NVFP4: one FP8 scale per 16 values plus a tensor scale. MXFP8: one power-of-two scale per 32 FP8 values.</noscript></div>
<figcaption>Block-scaled formats. Narrower blocks and a finer scale make NVFP4 track local magnitude better than MXFP4, at 0.25 extra bits per value.</figcaption>
</figure>

```python
import numpy as np, ml_dtypes as md
rng = np.random.default_rng(0)
FP4 = np.array(sorted({float(v) for v in np.arange(-6, 6.01, 0.25).astype(md.float4_e2m1fn)}))

def to_fp4(x):                                   # round to nearest E2M1 value
    return FP4[np.abs(x[..., None] - FP4).argmin(-1)]

def nvfp4(x, block=16):
    st = np.abs(x).max() / (6 * 448)             # FP32 tensor scale
    xb = x.reshape(-1, block)
    sb = (np.abs(xb).max(1, keepdims=True) / (6 * st)).astype(md.float8_e4m3fn).astype(np.float32)
    sb = np.where(sb == 0, 1, sb)
    return (to_fp4(xb / (sb * st)) * sb * st).reshape(x.shape)

def mxfp4(x, block=32):
    xb = x.reshape(-1, block)
    e = np.ceil(np.log2(np.abs(xb).max(1, keepdims=True) / 6 + 1e-30))   # E8M0, rounded up
    s = 2.0 ** e
    return (to_fp4(xb / s) * s).reshape(x.shape)

def int4_per_row(x, g):
    xb = x.reshape(-1, g); s = np.abs(xb).max(1, keepdims=True) / 7
    return (np.clip(np.round(xb / s), -7, 7) * s).reshape(x.shape)

sqnr = lambda x, y: 10 * np.log10((x ** 2).sum() / ((x - y) ** 2).sum())
gauss = rng.standard_normal(1 << 16).astype(np.float32)
heavy = rng.standard_t(df=3, size=1 << 16).astype(np.float32)          # heavy-tailed
for name, x in [("Gaussian", gauss), ("Student-t(3)", heavy)]:
    print(f"{name:13s} NVFP4 {sqnr(x, nvfp4(x)):5.2f} dB | MXFP4 {sqnr(x, mxfp4(x)):5.2f} dB"
          f" | INT4 g16 {sqnr(x, int4_per_row(x, 16)):5.2f} dB | INT4 g128 {sqnr(x, int4_per_row(x, 128)):5.2f} dB")
```

```text
Gaussian      NVFP4 20.45 dB | MXFP4 18.72 dB | INT4 g16 21.35 dB | INT4 g128 18.55 dB
Student-t(3)  NVFP4 20.88 dB | MXFP4 16.55 dB | INT4 g16 18.85 dB | INT4 g128 13.04 dB
```

Three lessons hide in those numbers. **Block size matters most**: INT4 with a scale per 16 values is 3–6 dB (half to a whole bit) better than INT4 per 128. **The element grid should match the distribution**: on Gaussian blocks a uniform INT4 grid is slightly *better* than E2M1, but on heavy-tailed data E2M1’s geometric spacing wins by about 2 dB — and real activations are heavy-tailed. **The scale’s precision matters**: NVFP4’s FP8 scale beats MXFP4’s power-of-two scale by 1.7 dB on Gaussian data and 4.3 dB on heavy tails. (The INT4 g16 column cheats slightly: its scale is full precision, which would cost 5 bits per value with an FP16 scale against NVFP4’s 4.5.) That combination — small blocks, a float element for heavy tails, a fine scale — is why NVFP4 became the default 4-bit format on Blackwell even though MXFP4 is the open standard.

<div class="callout hw"><span class="ct">Hardware, December 2026</span>
<p>FP4 matrix math (NVFP4 and MXFP4) is native on NVIDIA Blackwell (B200, B300, GB200/GB300, RTX 50-series) and MXFP4/MXFP6 on AMD MI350/MI355X. NVIDIA’s next generation, Rubin, stays with NVFP4 as its inference format: 50 PFLOPS per GPU and 288 GB of HBM4 at 19.2 TB/s in NVIDIA’s specifications (22 at launch), with partner systems announced for the second half of 2026. Hopper (H100/H200) has FP8 but no FP4 or INT4 tensor cores — 4-bit weights there are dequantized to FP8/BF16 in the kernel and save memory, not math.</p>
</div>

<details class="walk" id="walk-fp4" data-walk="qat/fp4"><summary>Block-scaled FP4: MXFP4 and NVFP4</summary></details>

## Block floating point

Block floating point is the older idea MX standardised: **integer mantissas sharing one exponent per block**. Intel’s Flexpoint (2017) used 16-bit mantissas with a 5-bit exponent shared across a whole tensor; Microsoft’s MSFP (Brainwave, 2020) used short mantissas with an 8-bit exponent shared across small blocks for datacenter inference. The trade-off is the same as for MX: the larger the block, the cheaper the scale and the more the largest element squeezes the small ones. MXINT8 is BFP with k = 32 and an E8M0 exponent.

## Integers

Two’s-complement integers with an external scale $s$ (and optionally a zero-point $z$): $x \approx s\,(q - z)$. INT8 is supported by every accelerator; INT4 math existed on Turing and Ampere tensor cores but not on Hopper or Blackwell, which bet on FP formats instead. Integer dot products accumulate exactly in INT32 — which is the point of integer-only inference (Chapter 3).

<aside class="side"><span class="sk">esoteric</span>Accumulators are a format too. A k-term INT8×INT8 dot product needs $\lceil\log_2 k\rceil + 15$ bits to be overflow-free; DSPs with 16- or 24-bit accumulators force smaller tiles or <em>accumulator-aware</em> quantization that bounds $\Vert w\Vert_1$ per output (A2Q, Colbert et al., 2023).</aside>

## NF4 and lookup formats

If the values are roughly Gaussian, put the levels at Gaussian *quantiles* so each code is used about equally often. **NF4** (QLoRA, 2023) does this for weights normalised by their block absmax, with an exact zero and asymmetric halves so that ±1 are both representable. Decoding is a 16-entry table lookup — cheap in a GPU register file, which is why NF4 is a *storage* format: the matmul still runs in BF16.

```python
import numpy as np
from scipy.stats import norm

offset = 0.9677083                                    # QLoRA's choice: quantiles of [1-offset, offset]
pos = norm.ppf(np.linspace(offset, 0.5, 9)[:-1]).tolist()
neg = (-norm.ppf(np.linspace(offset, 0.5, 8)[:-1])).tolist()
nf4 = np.sort(np.array(pos + [0] + neg)); nf4 /= np.abs(nf4).max()
print("NF4 levels:", np.round(nf4, 4))

rng = np.random.default_rng(0); w = rng.standard_normal((4096, 64))
def quant_table(w, table):                             # absmax per 64-weight block, nearest level
    s = np.abs(w).max(1, keepdims=True); x = w / s
    return table[np.abs(x[..., None] - table).argmin(-1)] * s
int4 = np.arange(-7, 8) / 7
for name, t in [("NF4", nf4), ("INT4 (sym)", int4)]:
    q = quant_table(w, t); print(f"{name:10s} SQNR {10*np.log10((w**2).sum()/((w-q)**2).sum()):.2f} dB")
```

```text
NF4 levels: [-1.     -0.6962 -0.5251 -0.3949 -0.2844 -0.1848 -0.091   0.      0.0796
  0.1609  0.2461  0.3379  0.4407  0.5626  0.723   1.    ]
NF4        SQNR 20.73 dB
INT4 (sym) SQNR 19.33 dB
```

## Binary and ternary

At one bit, a weight is its sign: $w_b = \alpha\cdot\operatorname{sign}(w)$ with $\alpha = \operatorname{mean}\vert w\vert$ (XNOR-Net, 2016). If activations are binary too, a dot product of $\pm1$ vectors becomes $n - 2\cdot\operatorname{popcount}(a \oplus b)$ — XNOR and popcount, no multipliers at all. **Ternary** weights add zero: TWN (2016) thresholds at $\Delta \approx 0.7\,\operatorname{mean}\vert w\vert$; **BitNet b1.58** (2024) scales by the absolute mean and rounds to $\lbrace-1, 0, +1\rbrace$ during training, so matmuls become additions and subtractions. $\log_2 3 \approx 1.58$ bits is the information content; practical packings spend 2 bits, or 8 bits for five trits ($3^5 = 243 \le 256$, i.e. 1.6 bits).

## Posits

Posits (Gustafson & Yonemoto, 2017; standardised in 2022 with exponent size es = 2) replace the fixed exponent field with a **run-length-encoded regime** followed by exponent and fraction bits. Values near ±1 get the most fraction bits; far from 1 the regime eats them. The result is *tapered precision*: better than a float of the same width near 1, worse at the extremes, with one exception value (NaR) instead of NaNs and infinities. Studies have shown 8-bit posits competitive with FP8 for inference, but no mainstream accelerator ships posit tensor units — they appear in research silicon and FPGAs. Compare posit⟨8,0⟩ and posit⟨8,1⟩ with E4M3 in the lab above.

## Logarithmic number systems

Store $\log_2\vert x\vert$ (plus a sign). Multiplication becomes **addition of logs**, and a power-of-two weight turns a multiply into a **shift** — attractive for multiplier-free hardware. Addition is the hard part: $\log_2(2^a + 2^b) = a + \log_2(1 + 2^{b-a})$ needs a lookup table or piecewise approximation. Log quantization of CNN weights and activations at 3–4 bits (Miyashita et al., 2016) and logarithmic formats for 4-bit training gradients (LUQ, 2022) are the main uses; power-of-two weights also appear in shift-only FPGA designs.

## Choosing a format

| Format | Bits/value | Range (max) | Relative precision | Where it shines (Dec 2026) |
|---|---|---|---|---|
| BF16 | 16 | 3.4e38 | 2⁻⁸ | Training; the reference |
| FP8 E4M3 | 8 | 448 | 2⁻⁴ | W8A8 inference on Hopper+; KV cache |
| FP8 E5M2 | 8 | 57 344 | 2⁻³ | Gradients |
| INT8 | 8 | 127·s | uniform | Every NPU, CPU, DSP |
| MXFP8 | 8.25 | per block | 2⁻⁴ | Training on Blackwell/MI350 |
| FP6 (MX) | 6.25 | per block | 2⁻³–2⁻⁴ | Accuracy-critical 6-bit on Blackwell |
| NVFP4 | 4.5 | per 16 | 2⁻² + FP8 scale | W4A4 on Blackwell |
| MXFP4 | 4.25 | per 32 | 2⁻² + 2ᵏ scale | Open-standard FP4; MI350; gpt-oss-style checkpoints |
| INT4 g128 | ≈4.16 | per 128 | uniform | Weight-only (W4A16) everywhere |
| NF4 | ≈4.13 | per 64 | Gaussian quantiles | QLoRA base weights |
| Ternary | 1.58–2 | ×scale | 3 levels | Trained-from-scratch ternary models |

<div class="callout ponder"><span class="ct">Open question</span>
<p>Block scaling made FP4 viable by spending 0.25–0.5 bits per value on metadata. At 2 bits, the same metadata would be 12–25 % of the budget. Is the next step smaller elements with even finer (and therefore more expensive) scales, vector codebooks (Chapter 7), or formats co-designed with rotations so the scale can be coarse again?</p>
</div>

## Key Takeaways

- A format decides where its 2ᵇ levels sit: integers evenly, floats geometrically, lookup formats anywhere.
- FP8 E4M3 (max 448) is the near-lossless 8-bit inference format; E5M2 is for gradients.
- FP4 E2M1 has eight magnitudes; it only works with a fine per-block scale — 32 values and a power of two (MXFP4) or 16 values and an FP8 scale (NVFP4).
- Block size matters more than element format: INT4 per 16 beats INT4 per 128 by several dB.
- Hardware support decides whether fewer bits mean less math: Hopper has FP8 but no FP4/INT4 math; Blackwell adds FP6/FP4.

## Check Yourself

<details class="check"><summary>How many bits per value does NVFP4 cost for a 4096×4096 weight, and how much of that is metadata?</summary>
<p>4 bits per element + 8 bits per 16 elements (0.5) + one 32-bit tensor scale (32/16.8 M ≈ 0) ≈ 4.5 bits. One ninth of the storage is metadata.</p></details>
<details class="check"><summary>Why is E4M3 rather than E5M2 used for forward-pass tensors?</summary>
<p>Weights and activations, once scaled, need precision more than range: E4M3 has 3 mantissa bits (relative error ≈ 6 %) and a 448 maximum, which per-tensor/per-channel scaling easily fits. Gradients span many more orders of magnitude, so E5M2’s extra exponent bit matters there.</p></details>
<details class="check"><summary>A block of 32 values has max |x| = 5.0. What scale does MXFP4 choose, and what fraction of the E2M1 range is used?</summary>
<p>Scale $= 2^{\lceil\log_2(5/6)\rceil} = 2^0 = 1$, so the block maximum maps to 5.0 → rounds to 4 or 6 in E2M1, using most of the range. With $\max\vert x\vert = 3.1$ the scale is still 1 ($2^{\lceil\log_2 0.517\rceil} = 2^0$), and the block only reaches E2M1’s value 3: half the codes above 3 are wasted. NVFP4’s FP8 scale would map 3.1 close to 6.</p></details>
<details class="check"><summary>Why is NF4 a storage format rather than a compute format?</summary>
<p>Its levels are not evenly spaced and not powers of two, so no multiplier can consume NF4 codes directly. Kernels look up each code in a 16-entry table (in registers), rescale, and multiply in BF16. It saves memory and bandwidth, not math.</p></details>
<details class="check"><summary>How does a binary (±1) dot product become XNOR + popcount?</summary>
<p>Encode +1 as bit 1 and −1 as bit 0. Products are +1 where bits agree (XNOR = 1) and −1 where they differ, so the dot product is matches − mismatches = n − 2·popcount(a XOR b), equivalently 2·popcount(XNOR(a, b)) − n.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| FP8 Formats for Deep Learning | Micikevicius et al., 2022 | [arXiv:2209.05433](https://arxiv.org/abs/2209.05433) | E4M3/E5M2 definitions |
| OCP Microscaling Formats (MX) Specification v1.0 | Open Compute Project, 2023 | [opencompute.org](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | MXFP8/6/4, MXINT8, E8M0, k = 32 |
| Microscaling Data Formats for Deep Learning | Rouhani et al., 2023 | [arXiv:2310.10537](https://arxiv.org/abs/2310.10537) | MX evaluation |
| Introducing NVFP4 for efficient and accurate low-precision inference | NVIDIA, 2025 | [developer.nvidia.com](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) | NVFP4 two-level scaling |
| A Study of BFLOAT16 for Deep Learning Training | Kalamkar et al., 2019 | [arXiv:1905.12322](https://arxiv.org/abs/1905.12322) | BF16 |
| Flexpoint | Köster et al., 2017 | [arXiv:1711.02213](https://arxiv.org/abs/1711.02213) | Tensor-shared exponent |
| QLoRA (NF4) | Dettmers et al., 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | NF4 construction |
| XNOR-Net | Rastegari et al., 2016 | [arXiv:1603.05279](https://arxiv.org/abs/1603.05279) | Binary weights and activations |
| Ternary Weight Networks | Li et al., 2016 | [arXiv:1605.04711](https://arxiv.org/abs/1605.04711) | Ternary threshold |
| Beating Floating Point at its Own Game: Posit Arithmetic | Gustafson & Yonemoto, 2017 | [doi](https://doi.org/10.14529/jsfi170206) | Posits |
| Convolutional Neural Networks using Logarithmic Data Representation | Miyashita et al., 2016 | [arXiv:1603.01025](https://arxiv.org/abs/1603.01025) | Log quantization |
| A2Q: Accumulator-Aware Quantization | Colbert et al., 2023 | [arXiv:2308.13504](https://arxiv.org/abs/2308.13504) | Accumulator bit-width constraint |
| ml_dtypes | Google / JAX, 2026 | [github](https://github.com/jax-ml/ml_dtypes) | Low-precision NumPy dtypes used in the code |
| Vera Rubin NVL72 | NVIDIA, 2026 | [nvidia.com](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | Rubin NVFP4 figures |

---

**Next:** [Chapter 3 — Quantization Fundamentals](03_quantization_fundamentals.md) — how real numbers are mapped onto these grids: scales, zero-points, granularity, and the arithmetic that runs on the result.

[← Back to Contents](./README.md)
