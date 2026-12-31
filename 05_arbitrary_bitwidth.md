---
title: "Arbitrary Bit-Width Quantization"
description: "Quantizing to widths the hardware does not name — 3, 5, 6, 7 bits, fractional averages, nested precisions: dense, aligned and bit-plane packing, FP6-style split layouts, the ExMy design space, bit-serial arithmetic, Matryoshka slicing, and where odd widths are native (FPGAs, dataflow, bit-serial ASICs)."
techniques: [arb, bitserial, matq]
related:
  - { id: chips, why: "How multipliers scale with operand width in silicon and on FPGAs." }
  - { id: vectorization, why: "Shifts, masks and SIMD unpacking." }
  - { id: langmod-qtech, why: "GGUF and EXL2/EXL3 formats that live at fractional bits per weight." }
---

[← Back to Contents](./README.md)

# Arbitrary Bit-Width Quantization

> **The one-sentence version:** Accuracy is a smooth function of bits but hardware offers a ladder of 16, 8 and 4, so the best operating point often lies between rungs — and you can reach it by packing odd widths into words, splitting values into bit-planes, computing bit-serially, or nesting precisions inside each other.

Most quantization literature asks “INT8 or INT4?” because those are the integer widths tensor cores have offered. But nothing about a neural network prefers powers of two. A 6-bit weight is often indistinguishable from 8-bit and 25 % smaller; a 3-bit weight can be the difference between a model fitting and not fitting. This chapter is about *every* width: how to choose one, how to store it, how to compute with it, and which hardware makes it free.

## The ladder problem

Plot task accuracy against bits per weight for any model and the curve is smooth: flat from 16 bits down to about 6, a gentle knee around 4–5, and a cliff below 3. Hardware samples that curve at three points. Everything in between is reachable only by packing or by mixing:

| Format / scheme | Bits per weight | How it is reached |
|---|---|---|
| FP6-LLM / MXFP6 | 6 (6.25) | 6-bit elements, split 2+4 for aligned access (§4) |
| GGUF Q6_K · Q5_K · Q3_K | 6.5625 · 5.5 · 3.4375 | k-quant super-blocks (Chapter 7) |
| EXL2 / EXL3 | any, e.g. 3.25 | per-layer and per-group mixtures of widths |
| INT3 g128 | ≈ 3.15 | 3-bit values packed 10 per 32-bit word |
| BitNet b1.58 | 1.58 (packed 1.6 or 2) | ternary; 5 trits per byte |
| Matryoshka int8 → int4 → int2 | 8 / 4 / 2 from one checkpoint | most-significant-bit slicing (§7) |

<aside class="side"><span class="sk">why it pays</span>In a memory-bound kernel (LLM decode, Chapter 1) time is proportional to bytes read, so 6-bit weights are 25 % faster than 8-bit and 3-bit is 25 % faster than 4-bit — <em>if</em> unpacking keeps up with memory.</aside>

## How many bits does a tensor need?

Bits are an upper bound on information. A 4-bit quantizer on Gaussian weights does not use its sixteen codes equally — the outer codes are rare — so the *entropy* of the codes is below 4 bits. That gap is what entropy coding (Deep Compression’s Huffman stage, Chapter 15) and non-power-of-two widths exploit.

```python
import numpy as np
rng = np.random.default_rng(0)
w = rng.standard_normal(1_000_000)

def codes(x, bits, clip):                         # symmetric uniform, levels -(2^(b-1)-1) .. 2^(b-1)-1
    q = 2 ** (bits - 1) - 1; s = clip / q
    return np.clip(np.round(x / s), -q, q).astype(int), s

def entropy(c):
    p = np.bincount(c - c.min()) / c.size; p = p[p > 0]
    return -(p * np.log2(p)).sum()

for bits, clip in [(3, 2.15), (4, 2.55), (5, 2.94), (6, 3.29), (8, 3.92)]:   # ACIQ Gaussian clips (Ch 4)
    c, s = codes(w, bits, clip)
    sq = 10 * np.log10((w ** 2).sum() / ((w - c * s) ** 2).sum())
    print(f"{bits} bits: {2**bits - 1:3d} levels used, code entropy {entropy(c):.2f} bits, SQNR {sq:5.2f} dB")
```

```text
3 bits:   7 levels used, code entropy 2.50 bits, SQNR 13.10 dB
4 bits:  15 levels used, code entropy 3.49 bits, SQNR 18.87 dB
5 bits:  31 levels used, code entropy 4.39 bits, SQNR 24.32 dB
6 bits:  63 levels used, code entropy 5.28 bits, SQNR 29.71 dB
8 bits: 255 levels used, code entropy 7.07 bits, SQNR 40.56 dB
```

Two readings. Information-theoretically a 4-bit Gaussian code could be stored in about 3.5 bits with an entropy coder; and SQNR rises by roughly 5–6 dB per bit across the whole range, so **every intermediate width is a distinct accuracy point**. The engineering question is only whether you can store and compute with it efficiently.

## Packing odd widths

{% include spec.html id="arb" %}

Three layouts dominate. **Dense** packing writes values back to back in a bitstream: no waste, but some values straddle two words and need an extra shift-and-OR to reassemble. **Word-aligned** packing puts ⌊32/b⌋ values in each 32-bit word and wastes the remainder — 10 three-bit values and 2 idle bits per word. **Bit-plane** (bit-sliced) packing stores bit *k* of 32 consecutive values in one word: $b$ words for 32 values, perfectly aligned, and the planes can be read selectively.

<div class="lab" data-lab="pack" id="lab-pack"><noscript>Interactive lab: storage efficiency, values per word, straddling fraction and unpack cost for 1–8-bit values in 8- or 32-bit words, packed densely, word-aligned, or as bit-planes.</noscript></div>

```python
import numpy as np
rng = np.random.default_rng(1)

def pack_dense(q, b):                               # LSB-first bitstream into uint32 words
    bits = ((q[:, None] >> np.arange(b, dtype=np.uint64)) & 1).ravel()
    bits = np.concatenate([bits, np.zeros((-bits.size) % 32, np.uint64)])
    return (bits.reshape(-1, 32) << np.arange(32, dtype=np.uint64)).sum(1).astype(np.uint32)

def unpack_dense(words, b, n):
    bits = ((words[:, None].astype(np.uint64) >> np.arange(32, dtype=np.uint64)) & 1).ravel()[: n * b]
    return (bits.reshape(n, b) << np.arange(b, dtype=np.uint64)).sum(1)

def pack_aligned(q, b):                             # floor(32/b) values per word, no straddling
    per = 32 // b; q = np.concatenate([q, np.zeros((-q.size) % per, q.dtype)]).reshape(-1, per)
    return (q.astype(np.uint64) << (b * np.arange(per, dtype=np.uint64))).sum(1).astype(np.uint32)

def pack_planes(q, b):                              # plane k holds bit k of 32 consecutive values
    q = np.concatenate([q, np.zeros((-q.size) % 32, q.dtype)]).reshape(-1, 32)
    return np.stack([(((q >> np.uint64(k)) & np.uint64(1)) << np.arange(32, dtype=np.uint64)).sum(1) for k in range(b)], 1).astype(np.uint32)

n = 1_000_000
for b in (3, 5, 6):
    q = rng.integers(0, 2 ** b, n).astype(np.uint64)
    d, a, p = pack_dense(q, b), pack_aligned(q, b), pack_planes(q, b)
    assert np.array_equal(unpack_dense(d, b, n), q)
    print(f"{b}-bit x 1M: dense {d.nbytes/1e3:7.1f} kB | aligned {a.nbytes/1e3:7.1f} kB ({32//b}/word) | "
          f"planes {p.nbytes/1e3:7.1f} kB | as INT8 {n/1e3:7.1f} kB")
```

```text
3-bit x 1M: dense   375.0 kB | aligned   400.0 kB (10/word) | planes   375.0 kB | as INT8  1000.0 kB
5-bit x 1M: dense   625.0 kB | aligned   666.7 kB (6/word) | planes   625.0 kB | as INT8  1000.0 kB
6-bit x 1M: dense   750.0 kB | aligned   800.0 kB (5/word) | planes   750.0 kB | as INT8  1000.0 kB
```

<details class="walk" id="walk-pack" data-walk="qat/pack"><summary>Packing odd widths: 3-bit or 6-bit codes into bytes</summary></details>

### Split layouts: how FP6-LLM makes 6 bits aligned

Six bits do not divide 32, and dense 6-bit packing makes a GPU thread’s loads straddle words — unacceptable for a kernel that must read at full bandwidth. FP6-LLM (Xia et al., 2024) splits each 6-bit value into a **2-bit segment and a 4-bit segment**, stored in two separate arrays that are each perfectly aligned (16 two-bit pieces and 8 four-bit pieces per 32-bit word), and stitches them back in registers with shifts and ORs. The same trick generalises: any width is a sum of power-of-two widths (5 = 4 + 1, 3 = 2 + 1, 7 = 4 + 2 + 1), each stored as its own aligned plane. Bit-planes are the limiting case 1 + 1 + … + 1.

```python
import numpy as np
rng = np.random.default_rng(2)
v = rng.integers(0, 64, 4096).astype(np.uint32)            # 6-bit codes (e.g. FP6 E3M2 bit patterns)
hi, lo = v >> 4, v & 0xF                                    # 2-bit and 4-bit segments
hi_words = (hi.reshape(-1, 16) << (2 * np.arange(16, dtype=np.uint32))).sum(1, dtype=np.uint64).astype(np.uint32)
lo_words = (lo.reshape(-1, 8) << (4 * np.arange(8, dtype=np.uint32))).sum(1, dtype=np.uint64).astype(np.uint32)

# a "kernel" reconstructing element i with two aligned loads, two shifts, two masks and one OR
i = np.arange(4096)
h = (hi_words[i // 16] >> (2 * (i % 16))) & 0x3
l = (lo_words[i // 8] >> (4 * (i % 8))) & 0xF
print("reconstructed exactly:", np.array_equal((h << 4) | l, v))
print("bytes:", hi_words.nbytes + lo_words.nbytes, "for", v.size, "values =", (hi_words.nbytes + lo_words.nbytes) * 8 / v.size, "bits each")
```

```text
reconstructed exactly: True
bytes: 3072 for 4096 values = 6.0 bits each
```

### Unpacking without multiplies: lookup tables

At 1–4 bits there are so few distinct weight values that a CPU kernel can skip dequantization entirely. **T-MAC** (Wei et al., 2024) groups $g$ weight bits, precomputes for each group of activations the $2^g$ possible partial sums, and replaces the multiply-accumulate with a table lookup indexed by the packed weight bits — the arithmetic cost becomes independent of the bit-width up to a point, and low-bit LLMs run faster on laptop CPUs than with dequantize-then-multiply kernels. The same idea runs in hardware as LUT-based arithmetic on FPGAs.

## Arbitrary-width floating point

Floats have a second free parameter: given $b$ bits, how many go to the exponent? $E$ exponent bits buy about $2^E$ binades of dynamic range; $M$ mantissa bits buy $2^M$ levels per binade. With a scale absorbing the overall magnitude (searched per tensor below), the question is which split best matches the *shape* of the data.

```python
import numpy as np
rng = np.random.default_rng(3)

def minifloat_grid(e, m):
    """Non-negative values of a 1+e+m-bit float, IEEE-like bias, no inf/NaN; e = 0 means a uniform integer grid."""
    if e == 0: return np.arange(2 ** m) / (2 ** m - 1)
    bias, vals = 2 ** (e - 1) - 1, []
    for E in range(2 ** e):
        for Mt in range(2 ** m):
            vals.append(2.0 ** (1 - bias) * Mt / 2 ** m if E == 0 else 2.0 ** (E - bias) * (1 + Mt / 2 ** m))
    v = np.unique(vals); return v / v.max()

def best_sqnr(x, grid):                       # symmetric grid, best per-tensor scale by search
    g = np.concatenate([-grid[::-1], grid]); best = -1
    for c in np.quantile(np.abs(x), [0.99, 0.995, 0.999, 0.9995, 0.9999, 1.0]):
        q = g[np.abs((x / c)[:, None] - g).argmin(1)] * c
        best = max(best, 10 * np.log10((x ** 2).sum() / ((x - q) ** 2).sum()))
    return best

xs = {"Gaussian": rng.standard_normal(40_000), "Laplace": rng.laplace(size=40_000), "Student-t(3)": rng.standard_t(3, 40_000)}
for b in (4, 5, 6):
    row = []
    for e in range(0, b - 1):
        m = b - 1 - e; name = f"INT{b}" if e == 0 else f"E{e}M{m}"
        row.append(name + " " + "/".join(f"{best_sqnr(x, minifloat_grid(e, m)):4.1f}" for x in xs.values()))
    print(f"{b} bits (Gauss/Laplace/t3 dB): " + " | ".join(row))
```

```text
4 bits (Gauss/Laplace/t3 dB): INT4 18.9/15.6/ 9.6 | E1M2 18.9/15.6/ 9.6 | E2M1 19.0/17.2/11.5
5 bits (Gauss/Laplace/t3 dB): INT5 24.4/20.1/12.5 | E1M3 24.4/20.1/12.5 | E2M2 25.0/22.7/15.0 | E3M1 19.7/19.8/19.5
6 bits (Gauss/Laplace/t3 dB): INT6 29.9/24.8/15.3 | E1M4 29.9/24.8/15.3 | E2M3 30.9/28.3/19.0 | E3M2 25.6/25.6/25.4 | E4M1 19.7/19.8/19.8
```

Three patterns. **E1 is an integer grid** — a 1-bit exponent with subnormals produces evenly spaced levels, so E1M2 and INT4 tie exactly. For Gaussian data a 2-bit exponent edges out the integer grid at every width (E2M1, E2M2, E2M3). **Heavier tails pull the optimum toward more exponent bits**: on Student-t(3) data E3M1 beats E2M2 at 5 bits by 4.5 dB and E3M2 beats E2M3 at 6 bits by 6 dB. That is why the MX specification offers *both* FP6 variants, and why research formats tune the split per tensor. On FPGAs, nothing stops you choosing it per layer.

## Bit-serial and bit-plane arithmetic

{% include spec.html id="bitserial" %}

A $b$-bit integer is a weighted sum of bit-planes: $w = \sum_{i} 2^i w_i$ (with the most significant plane negated for two’s complement). A dot product therefore decomposes into $b_w \times b_a$ binary dot products, each an AND followed by a popcount:

$$\langle w, a\rangle \;=\; \sum_{i=0}^{b_w-1}\sum_{j=0}^{b_a-1} \sigma_i\, 2^{i+j}\,\operatorname{popcount}(w_i \wedge a_j),\qquad \sigma_{b_w-1} = -1,\ \text{else } \sigma_i = +1.$$

Latency scales with $b_w \cdot b_a$, so **every bit saved is speed**, at any width — the property Stripes (2016), Bit Fusion (2018) and BISMO (2018) built hardware around, and that FPGA overlays still exploit.

<figure class="algo" data-intro="A bit-serial dot product: the only arithmetic is AND, popcount, shift and add. Cost grows with the product of the two bit-widths.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Bit-serial dot product of b_w-bit weights and b_a-bit activations</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>signed weights w (b_w bits, two’s complement), unsigned activations a (b_a bits), length n</div>
<ol class="algo-lines">
<li data-note="Slice both vectors into bit-planes. Each plane is an n-bit mask that packs into ⌈n/64⌉ machine words.">Wᵢ ← bitplane(w, i) for i &lt; b_w ;  Aⱼ ← bitplane(a, j) for j &lt; b_a</li>
<li data-note="Accumulator wide enough for n · 2^(b_w+b_a).">acc ← 0</li>
<li data-note="Outer loop over weight planes. The most significant weight plane carries −2^(b_w−1) in two’s complement.">for i ← 0 … b_w − 1:</li>
<li class="i1" data-note="Inner loop over activation planes.">for j ← 0 … b_a − 1:</li>
<li class="i2" data-note="One binary dot product: AND the two planes, count the ones. 64 MACs per instruction on a 64-bit CPU; thousands per cycle in a LUT fabric.">p ← popcount(Wᵢ ∧ Aⱼ)</li>
<li class="i2" data-note="Weight it by its place value and sign and accumulate. Shifts, not multiplies.">acc ← acc + σᵢ · (p ≪ (i + j))</li>
<li data-note="Total cost: b_w × b_a passes. Dropping weights from 4 to 3 bits saves a quarter of the work — not possible on fixed-width hardware.">return acc <i>▷ b_w · b_a passes</i></li>
</ol>
<div class="algo-sig"><b>out</b>exact integer ⟨w, a⟩</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

```python
import numpy as np
rng = np.random.default_rng(4)

def bitserial_dot(w, a, bw, ba):
    wu = w & ((1 << bw) - 1)                                   # two's-complement bit patterns
    acc, passes = 0, 0
    for i in range(bw):
        Wi = (wu >> i) & 1; sign = -1 if i == bw - 1 else 1
        for j in range(ba):
            Aj = (a >> j) & 1
            acc += sign * (int(np.count_nonzero(Wi & Aj)) << (i + j)); passes += 1
    return acc, passes

n = 4096
for bw, ba in [(8, 8), (4, 4), (3, 4), (2, 2)]:
    w = rng.integers(-(1 << (bw - 1)), 1 << (bw - 1), n); a = rng.integers(0, 1 << ba, n)
    got, passes = bitserial_dot(w, a, bw, ba)
    print(f"W{bw}A{ba}: exact = {got == int(w @ a)}, AND+popcount passes = {passes:2d}  (relative cost {passes / 64:.3f} of W8A8)")
```

```text
W8A8: exact = True, AND+popcount passes = 64  (relative cost 1.000 of W8A8)
W4A4: exact = True, AND+popcount passes = 16  (relative cost 0.250 of W8A8)
W3A4: exact = True, AND+popcount passes = 12  (relative cost 0.188 of W8A8)
W2A2: exact = True, AND+popcount passes =  4  (relative cost 0.062 of W8A8)
```

<details class="walk" id="walk-bitserial" data-walk="qat/bitserial"><summary>Bit-serial arithmetic: one bit-plane at a time</summary></details>

## Matryoshka and any-precision nesting

{% include spec.html id="matq" %}

Integers nest: the top $r$ bits of an INT8 code are an INT$r$ code on a grid $2^{8-r}$ times coarser. **Matryoshka Quantization** (MatQuant; Nair et al., ICML 2025) trains — with QAT or OmniQuant — a single INT8 model whose most-significant-bit slices are *also* good INT4 and INT2 models, by summing the loss at every precision. **Any-Precision LLM** (Park et al., 2024) goes the other way: start from a 3-bit seed and add bits incrementally so that one stored model serves 3- to 8-bit inference, reading only the planes it needs. MatGPTQ (2026) brings the nesting to one-shot PTQ. Bit-plane storage (above) is the natural layout for both.

```python
import numpy as np
rng = np.random.default_rng(5)
w = rng.standard_normal(1_000_000) * 0.02
sq = lambda x, y: 10 * np.log10((x ** 2).sum() / ((x - y) ** 2).sum())

s8 = np.abs(w).max() / 127
q8 = np.clip(np.round(w / s8), -128, 127).astype(int)
for r in (6, 4, 3, 2):
    shift = 8 - r
    sliced = np.clip(np.round(q8 / 2 ** shift), -(2 ** (r - 1)), 2 ** (r - 1) - 1) * 2 ** shift * s8   # MSB slice (rounded)
    qmax = 2 ** (r - 1) - 1
    direct = np.clip(np.round(w / (np.abs(w).max() / qmax)), -qmax, qmax) * (np.abs(w).max() / qmax)
    c = {6: 3.29, 4: 2.55, 3: 2.15, 2: 1.71}[r] * w.std()                                                # ACIQ-clipped direct
    clipped = np.clip(np.round(w / (c / qmax)), -qmax, qmax) * (c / qmax)
    print(f"int{r}: sliced from int8 {sq(w, sliced):5.2f} dB | direct absmax {sq(w, direct):5.2f} dB | direct, tuned clip {sq(w, clipped):5.2f} dB")
```

```text
int6: sliced from int8 26.42 dB | direct absmax 26.96 dB | direct, tuned clip 29.68 dB
int4: sliced from int8 15.08 dB | direct absmax 14.03 dB | direct, tuned clip 18.87 dB
int3: sliced from int8  9.09 dB | direct absmax  6.68 dB | direct, tuned clip 13.11 dB
int2: sliced from int8  3.26 dB | direct absmax  0.23 dB | direct, tuned clip  5.94 dB
```

Slicing an untrained INT8 model is as good as or better than direct absmax quantization at each width (its two’s-complement slices keep the extra negative level and effectively clip the top), but both are far below a well-clipped direct quantizer at 2–3 bits, because the INT8 range was chosen for INT8. That gap is exactly what Matryoshka training closes: it moves the weights (and the shared range) so the coarse slices are good too, reporting int2 slices up to several points more accurate than directly trained int2 models.

<details class="walk" id="walk-matq" data-walk="qat/matq"><summary>Matryoshka quantization: a 4-bit model inside the 8-bit one</summary></details>

## Where arbitrary widths are native

| Platform | Odd widths? | How | Pays in |
|---|---|---|---|
| NVIDIA/AMD GPUs | storage only (FP6 is native on Blackwell/MI355X tensor cores) | pack → unpack in registers → BF16/FP8 math | memory-bound kernels (decode) |
| CPUs | storage; LUT compute at 1–4 bits | SIMD shifts/masks, T-MAC lookup tables | bandwidth and cache footprint |
| FPGAs | fully native | LUT-mapped multipliers sized per layer; cost grows with $b_w \cdot b_a$ | area → parallelism → throughput |
| Bit-serial ASICs / overlays | native | time ∝ $b_w \cdot b_a$ | latency and energy per bit |
| Dataflow fabrics (FINN, hls4ml) | native, per layer | each layer’s engine built at its own width (Chapter 19) | balance of the pipeline |

On fixed-width accelerators, arbitrary widths are a *memory* optimization. On reconfigurable and bit-serial hardware they are a *compute* optimization too — which is why the training toolchains for FPGAs (Brevitas, QKeras, QONNX) let every layer choose its own weight and activation bits, and why mixed-precision search (Chapter 9) is routine there.

{% include recipe.html id="fpga-dataflow" %}

<div class="callout ponder"><span class="ct">Open question</span>
<p>If bit-plane storage plus bit-serial compute makes cost exactly linear in bits, the optimal network might use a different width for every channel — or every token. What would a training objective look like that trades accuracy against a continuous bit budget, and could hardware schedule it?</p>
</div>

## Key Takeaways

- Accuracy is smooth in bits; hardware offers 16/8/4. Packing and mixing reach the points in between.
- Dense packing wastes nothing but straddles words; aligned packing wastes the remainder; bit-planes and split layouts (FP6-LLM’s 2+4) give aligned access for any width.
- With a per-block scale, the best exponent/mantissa split depends on the tails and on the width.
- Bit-serial arithmetic makes cost proportional to w-bits × a-bits — every bit saved is speed.
- Matryoshka/any-precision models serve several bit-widths from one bit-plane checkpoint.
- Odd widths save memory on GPUs and CPUs, and save compute on FPGAs, dataflow fabrics and bit-serial hardware.

## Check Yourself

<details class="check"><summary>How many bytes do one million 5-bit values take densely packed, word-aligned in 32-bit words, and as INT8?</summary>
<p>Dense: 5 Mbit = 625 kB. Aligned: 6 values per word → 166 667 words → ≈ 667 kB (2 wasted bits per word). INT8: 1 000 kB.</p></details>
<details class="check"><summary>Why does FP6-LLM split 6-bit values into 2-bit and 4-bit parts instead of packing them densely?</summary>
<p>Dense 6-bit packing makes many values straddle 32-bit words, so GPU threads would need unaligned, divergent loads and extra shifts. Separate 2-bit and 4-bit arrays are each perfectly aligned; reconstruction is two aligned loads, shifts and an OR.</p></details>
<details class="check"><summary>A bit-serial engine runs W8A8 in 64 passes. How many passes for W4A8, W3A4 and W2A2?</summary>
<p>32, 12 and 4 — cost is proportional to $b_w \times b_a$.</p></details>
<details class="check"><summary>Why is slicing the top 4 bits of an INT8 model usually worse than quantizing directly to INT4 with a tuned clip?</summary>
<p>The INT8 range (absmax) is chosen so that clipping is negligible at 8 bits; sliced to 4 bits it inherits that wide range and wastes resolution. A direct INT4 quantizer clips at ≈ 2.5σ instead. Matryoshka training adjusts the weights and range so that the slices are good too.</p></details>
<details class="check"><summary>On which hardware do arbitrary bit-widths save compute, not just memory?</summary>
<p>Reconfigurable and bit-serial hardware: FPGAs (multiplier area grows with operand widths, so narrower operands mean more parallel MACs), bit-serial ASICs/overlays (time ∝ bits), and dataflow fabrics that build each layer at its own width. On fixed-width GPUs/NPUs, odd widths are unpacked to a native type before the math.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| FP6-LLM: Efficiently Serving LLMs Through FP6-Centric Algorithm-System Co-Design | Xia et al., 2024 | [arXiv:2401.14112](https://arxiv.org/abs/2401.14112) | 2+4 split layout, FP6 kernels |
| Any-Precision LLM | Park et al., ICML 2024 | [arXiv:2402.10517](https://arxiv.org/abs/2402.10517) | Incremental, nested precisions |
| Matryoshka Quantization | Nair, Datta, Dean, Jain & Kusupati, ICML 2025 | [arXiv:2502.06786](https://arxiv.org/abs/2502.06786) | MSB-sliced multi-precision training |
| MatGPTQ: Post-Training Matryoshka Quantization | 2026 | [arXiv:2602.03537](https://arxiv.org/abs/2602.03537) | One-shot nested PTQ |
| Stripes: Bit-Serial Deep Neural Network Computing | Judd et al., MICRO 2016 | [doi](https://doi.org/10.1109/MICRO.2016.7783722) | Bit-serial accelerators |
| Bit Fusion | Sharma et al., ISCA 2018 | [arXiv:1712.01507](https://arxiv.org/abs/1712.01507) | Bit-level dynamically composable arithmetic |
| BISMO: A Scalable Bit-Serial Matrix Multiplication Overlay | Umuroglu et al., FPL 2018 | [arXiv:1806.08862](https://arxiv.org/abs/1806.08862) | Bit-serial FPGA overlay |
| T-MAC | Wei et al., 2024 | [arXiv:2407.00088](https://arxiv.org/abs/2407.00088) | LUT-based low-bit CPU kernels |
| Brevitas | AMD / Xilinx Research | [github](https://github.com/Xilinx/brevitas) | Arbitrary-precision QAT for FPGAs |
| OCP MX Specification v1.0 | OCP, 2023 | [opencompute.org](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | FP6 E2M3/E3M2 variants |

---

**Next:** [Chapter 6 — Classic PTQ: Equalize, Correct, Round](06_classic_ptq.md) — the post-training toolbox that made INT8 (and then INT4) CNNs work without retraining.

[← Back to Contents](./README.md)
