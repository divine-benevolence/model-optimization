---
title: "Outliers, Rotations & W4A4"
description: "Quantizing activations as well as weights: why LLM activations have outlier channels and massive activations, and the four answers — migrate them (SmoothQuant), group or reorder them (ZeroQuant, RPTQ), learn transforms (OmniQuant, SpinQuant, FlatQuant), rotate them (QuaRot) — then block-scaled FP4 W4A4 on Blackwell and KV-cache quantization."
techniques: [smooth, zeroq, rptq, omni, quarot, spin, flat, fp4wa, kvq]
related:
  - { id: langmod-qtech, why: "FP8, SmoothQuant, rotations and NVFP4 from the LLM-serving side." }
  - { id: langmod-kv, why: "KV-cache paging, quantization and eviction in depth." }
  - { id: nvidia, why: "Tensor-core generations and which formats each supports." }
---

[← Back to Contents](./README.md)

# Outliers, Rotations & W4A4

> **The one-sentence version:** To run the matmul itself in 8 or 4 bits you must quantize activations, and LLM activations hide a few enormous channels; every method in this chapter either moves that magnitude into the weights, spreads it across all channels with an orthogonal rotation, or contains it inside a small block with its own scale.

Weight-only quantization (Chapter 7) saves bytes. Saving *compute* — the dominant cost of prefill, large-batch decode and vision models — requires feeding low-precision operands to low-precision math units: W8A8 (INT8 or FP8) on Ampere and Hopper, W4A4 (NVFP4 or MXFP4) on Blackwell. Weights are well behaved. Activations are not.

## Where the outliers come from

Three phenomena make transformer activations hard to quantize:

- **Outlier feature dimensions.** Above roughly 6.7 B parameters, a handful of hidden dimensions carry values 20–100× larger than the rest, in most layers and for most tokens (Dettmers et al., 2022). They live in the inputs to the QKV projections and the MLP up/gate projections — right after a LayerNorm/RMSNorm.
- **Massive activations.** A few individual values — at specific dimensions, for specific tokens such as the first token or delimiters — reach 1 000–10 000× the median (Sun et al., 2024). They act as fixed biases for attention (attention sinks) and are essential to the model’s function.
- **Heavy-tailed down-projection inputs.** The input to the MLP down-projection (after SwiGLU) is the hardest tensor in the model: products of two activations, very heavy tails, token-dependent.

Per-token scales (Chapter 3) fix loud *tokens*; per-channel weight scales fix loud *output* channels. Neither fixes loud *input* channels of the activation, because a GEMM contracts over that dimension — a scale per input channel of $X$ cannot be applied after the integer matmul. That is the problem this chapter solves.

<aside class="side"><span class="sk">why not per-channel X?</span>Y = XW sums over k. A scale per column k of X would have to multiply inside the sum — the integer kernel cannot do it. Scales per row of X (token) and per column of W (output) factor out of the sum; per-input-channel scales do not.</aside>

## SmoothQuant: migrate the difficulty

{% include spec.html id="smooth" %}

SmoothQuant (Xiao et al., 2022) rescales each input channel $j$: divide the activation by $s_j$ and multiply the matching row of the weight by $s_j$. The product is unchanged, $XW = (X\,\operatorname{diag}(s)^{-1})(\operatorname{diag}(s)\,W)$, and the division is folded into the preceding LayerNorm’s weight so it costs nothing at run time. The *migration strength* $\alpha$ splits the difficulty:

$$s_j = \frac{\max_t |X_{tj}|^{\alpha}}{\max_k |W_{jk}|^{1-\alpha}},\qquad \alpha \approx 0.5 \text{ (0.75–0.85 for models with stronger outliers).}$$

{% include pfig.html id="smooth" %}

<figure class="algo" data-fig="smooth" data-intro="SmoothQuant for one linear layer fed by a LayerNorm. Offline, calibration-only, closed-form.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">SmoothQuant</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>calibration activations X (tokens × d), weight W (d × d_out), migration strength α</div>
<ol class="algo-lines">
<li data-s="0" data-note="Per-input-channel maxima of the activation (over calibration tokens) and of the weight (over output channels). The activation side has a few huge channels; the weight side is flat.">a_j ← max_t |X[t, j]| ;  w_j ← max_k |W[j, k]|</li>
<li data-s="1" data-note="The smoothing factor balances the two: α = 0.5 makes both sides’ per-channel maxima equal to √(a_j w_j).">s_j ← a_j^α / w_j^(1−α)</li>
<li data-s="2" data-note="Mathematically equivalent model: the output XW is unchanged for any positive s.">X ← X · diag(s)⁻¹ ;  W ← diag(s) · W</li>
<li data-s="2" data-note="Fold the division into the producer of X — the LayerNorm/RMSNorm weight (and bias) — so no extra op runs at inference.">fold diag(s)⁻¹ into the preceding LayerNorm γ (and β)</li>
<li data-s="2" data-note="Both operands now quantize well with simple schemes: per-tensor or per-token INT8/FP8 activations, per-channel weights.">quantize: W per-channel, X per-tensor (static) or per-token (dynamic)</li>
</ol>
<div class="algo-sig"><b>out</b>W8A8 model with the same function as the original</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import numpy as np
rng = np.random.default_rng(0)
T, K, N = 512, 1024, 1024
X = rng.standard_normal((T, K)); out = rng.choice(K, 10, replace=False)
X[:, out] *= rng.uniform(20, 60, 10)                         # systematic outlier input channels
W = rng.standard_normal((K, N)) * 0.02

def q8(A, axis):                                              # symmetric INT8 absmax along an axis
    s = np.abs(A).max(axis=axis, keepdims=True) / 127; return np.round(A / s).clip(-127, 127) * s
def w8a8(X, W, act="tensor"):
    Xq = q8(X, None) if act == "tensor" else q8(X, 1)        # static per-tensor or dynamic per-token
    return Xq @ q8(W, 0)                                     # weights per output channel

Y = X @ W; sq = lambda Yq: 10 * np.log10((Y ** 2).sum() / ((Y - Yq) ** 2).sum())
print(f"W8A8, per-token activations, no smoothing : {sq(w8a8(X, W, 'token')):5.1f} dB")
for alpha in (0.0, 0.3, 0.5, 0.7, 0.9):
    s = np.abs(X).max(0) ** alpha / np.abs(W).max(1) ** (1 - alpha)
    Xs, Ws = X / s, W * s[:, None]
    assert np.allclose(Xs @ Ws, Y)
    print(f"SmoothQuant alpha={alpha:.1f}: per-tensor {sq(w8a8(Xs, Ws, 'tensor')):5.1f} dB | per-token {sq(w8a8(Xs, Ws, 'token')):5.1f} dB")
```

```text
W8A8, per-token activations, no smoothing :  26.9 dB
SmoothQuant alpha=0.0: per-tensor  19.7 dB | per-token  26.4 dB
SmoothQuant alpha=0.3: per-tensor  30.0 dB | per-token  36.0 dB
SmoothQuant alpha=0.5: per-tensor  35.2 dB | per-token  39.1 dB
SmoothQuant alpha=0.7: per-tensor  34.9 dB | per-token  35.9 dB
SmoothQuant alpha=0.9: per-tensor  29.6 dB | per-token  29.7 dB
```

The optimum sits in the middle: push too little and the activations still have outliers; push too much and the *weights* do. SmoothQuant made W8A8 INT8 accurate for OPT-175B, BLOOM-176B and GLM-130B (reporting up to 1.56× speed-up and 2× memory reduction over FP16) and remains the standard way to make activations INT8-friendly on CPUs, NPUs and Ampere GPUs. On FP8 hardware it is often unnecessary — E4M3’s floating exponent absorbs channel-scale differences that INT8’s uniform grid cannot.

<details class="walk" id="walk-smooth" data-walk="llmq/smooth"><summary>SmoothQuant: move the difficulty from activations to weights</summary></details>

## ZeroQuant: fine-grained and dynamic

{% include spec.html id="zeroq" %}

ZeroQuant (Yao et al., 2022) established the hardware-friendly recipe that LLM serving still uses: **group-wise** weight quantization, **per-token dynamic** activation quantization computed inside fused kernels, and **layer-by-layer knowledge distillation** (LKD) to recover INT4/INT8 mixtures without the original training data. ZeroQuant-V2 added **low-rank compensation** (LoRC) — a small low-rank matrix fitted to the quantization error, the idea Chapter 15 develops as LQER and SVDQuant — and ZeroQuant-FP showed FP8 activations beat INT8 for LLMs.

<details class="walk" id="walk-zeroq" data-walk="llmq/zeroq"><summary>ZeroQuant: many small scales, chosen on the fly</summary></details>

## RPTQ: reorder, then group

{% include spec.html id="rptq" %}

If per-input-channel scales are impossible but group scales along the contraction dimension are possible (they are, with a group-wise GEMM), then put channels with similar ranges *in the same group*. RPTQ (Yuan et al., 2023) clusters activation channels by their (min, max) on calibration data with k-means, reorders the channels so that each cluster is contiguous, and gives each cluster its own scale. The permutation is folded into the producer’s output ordering and the consumer’s weight rows, so no gather runs at inference. Atom (2023) combined reordering with mixed precision — keep the outlier cluster in INT8, the rest in INT4.

{% include pfig.html id="rptq" %}

<details class="walk" id="walk-rptq" data-walk="llmq/rptq"><summary>RPTQ: sort the channels, then share scales</summary></details>

## OmniQuant: learn the transform and the clip

{% include spec.html id="omni" %}

OmniQuant (Shao et al., 2023) makes two hand-designed choices learnable, block by block, with gradient descent on the block’s output error over 128 calibration samples:

- **Learnable weight clipping (LWC)** — per-channel clip factors $\sigma(\gamma)\max W$ and $\sigma(\beta)\min W$ instead of min/max.
- **Learnable equivalent transformation (LET)** — per-channel *scale and shift* for activations (SmoothQuant’s $s$, plus a shift that centres asymmetric channels), applied to the linear layers and to the query/key pair inside attention, all folded into neighbouring weights after training.

Because the transforms are folded, the deployed model is an ordinary quantized model. OmniQuant gave strong W4A4, W3A16 and W2A16 results among reconstruction methods and is the template for AIMET’s AdaScale and for many 2024–25 successors.

<details class="walk" id="walk-omni" data-walk="llmq/omni"><summary>OmniQuant: learn the smoothing and the clip</summary></details>

## Rotations: spread the outliers out

{% include spec.html id="quarot" %}

An outlier is energy concentrated in a few coordinates. An **orthogonal rotation** $Q$ preserves energy ($\Vert xQ\Vert= \Vert x\Vert$) but, if $Q$ is “incoherent” — a random Hadamard matrix is the canonical choice — spreads each coordinate’s energy evenly over all coordinates. A vector with one entry of 100 and 4095 entries of 1 becomes 4096 entries of magnitude ≈ 1.8: quantizable.

{% include pfig.html id="quarot" %}

The trick that makes this free is **computational invariance** (SliceGPT, 2024): in a pre-norm transformer with RMSNorm, the residual stream can be rotated by any orthogonal $Q$ if the RMSNorm scale is first folded into the next weights, because $\operatorname{RMSNorm}(xQ) = \operatorname{RMSNorm}(x)\,Q$ when $\Vert xQ\Vert= \Vert x\Vert$. Every weight reading the residual stream absorbs $Q^\top$ on its input side; every weight writing it absorbs $Q$ on its output side. **QuaRot** (Ashkboos et al., 2024) applies such a rotation to the residual stream, adds **online** Hadamard transforms where a rotation cannot be folded — before the down-projection (its input is not on the residual stream) and on the keys and values for the KV cache — and then quantizes everything, weights with GPTQ, to 4 bits.

<figure class="algo" data-fig="rotate" data-intro="QuaRot in outline. Steps 1–2 change no numbers the model computes — they only change the basis the tensors live in.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">QuaRot — rotate, then quantize everything to 4 bits</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>pre-norm transformer with RMSNorm; random Hadamard Q (d × d); calibration data for GPTQ</div>
<ol class="algo-lines">
<li data-s="0" data-note="Fold each RMSNorm’s learned scale into the weights that read its output, so the norm becomes a pure x/‖x‖ — which commutes with orthogonal rotations.">fold RMSNorm γ into W_qkv, W_up, W_gate, W_lm_head</li>
<li data-s="1" data-note="Rotate the residual stream: inputs of every reading matrix get Qᵀ, outputs of every writing matrix get Q, the embedding gets Q. All folded offline — zero runtime cost.">W_in ← Qᵀ W_in ;  W_out ← W_out Q ;  E ← E Q</li>
<li data-s="2" data-note="The down-projection’s input (after SwiGLU) is not on the residual stream: apply an online Hadamard there (fast Walsh–Hadamard, O(d log d)) and fold its inverse into W_down.">online H before W_down ;  W_down ← Hᵀ W_down</li>
<li data-s="2" data-note="Keys and values: rotate per head with a Hadamard so the KV cache can be quantized to 4 bits; the query gets the same rotation so QKᵀ is unchanged.">online H on K (and Q), H on V ; fold into W_o</li>
<li data-s="3" data-note="Now every activation entering a matmul is outlier-free. Quantize weights with GPTQ (Chapter 7), activations per token with RTN, KV cache per head/group.">GPTQ weights to INT4 ; activations & KV → INT4 per token</li>
</ol>
<div class="algo-sig"><b>out</b>end-to-end W4A4KV4 model; reported within 0.47 WikiText-2 perplexity of FP16 on Llama-2-70B</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import numpy as np
from scipy.linalg import hadamard
rng = np.random.default_rng(1)
T, d, N = 256, 512, 512
X = rng.standard_normal((T, d)); X[:, rng.choice(d, 6, replace=False)] *= 40     # residual-stream outliers
W = rng.standard_normal((d, N)) * 0.03
Q = hadamard(d) / np.sqrt(d) * rng.choice([-1, 1], d)                              # random Hadamard (orthogonal)

def q4(A, axis):                                            # symmetric INT4, absmax per row (axis=1) or column (axis=0)
    s = np.abs(A).max(axis=axis, keepdims=True) / 7; return np.round(A / s).clip(-7, 7) * s
kurt = lambda A: ((A - A.mean()) ** 4).mean() / A.var() ** 2
Y = X @ W; sq = lambda Yq: 10 * np.log10((Y ** 2).sum() / ((Y - Yq) ** 2).sum())

Xr, Wr = X @ Q, Q.T @ W                                    # rotate activations, counter-rotate weights
print("invariant:", np.allclose(Xr @ Wr, Y), "| norms kept:", np.allclose(np.linalg.norm(Xr, axis=1), np.linalg.norm(X, axis=1)))
print(f"activation kurtosis: {kurt(X):7.1f} -> {kurt(Xr):5.2f}   (Gaussian = 3)")
print(f"W4A4 (per-token A, per-channel W): plain {sq(q4(X, 1) @ q4(W, 0)):5.2f} dB | rotated {sq(q4(Xr, 1) @ q4(Wr, 0)):5.2f} dB")
```

```text
invariant: True | norms kept: True
activation kurtosis:   222.3 ->  2.96   (Gaussian = 3)
W4A4 (per-token A, per-channel W): plain 11.60 dB | rotated 15.79 dB
```

<details class="walk" id="walk-quarot" data-walk="llmq/quarot"><summary>QuaRot: rotate the hidden states so that no channel stands out</summary></details>

{% include spec.html id="spin" %}

Not all rotations are equal: the variance of W4A4 accuracy across *random* Hadamard draws is large. **SpinQuant** (Liu et al., Meta, 2024) learns the rotation matrices instead, optimising them on the Stiefel manifold (Cayley SGD keeps them orthogonal) against the loss of the quantized network on a small calibration set, closing much of the W4A4KV4 gap that random rotations leave. SpinQuant rotations shipped in Meta’s quantized Llama models for on-device inference (ExecuTorch).

<details class="walk" id="walk-spin" data-walk="llmq/spin"><summary>SpinQuant: learn the rotation</summary></details>

{% include spec.html id="flat" %}

The 2024–25 generation generalises further. **DuQuant** combines block-diagonal rotations with a zig-zag channel permutation to redistribute outliers between blocks; **FlatQuant** learns a per-layer *affine* transform decomposed as a Kronecker product of two small matrices (cheap to apply online) that flattens both weight and activation distributions; **OSTQuant** learns orthogonal-plus-scaling transforms with a KL-top loss. FlatQuant reported under 1 % accuracy drop for W4A4 on Llama-3-70B. These are the strongest *integer* W4A4 methods; most production stacks in 2026 nevertheless moved to FP4 instead.

{% include pfig.html id="duquant" %}

{% include pfig.html id="flat" %}

<details class="walk" id="walk-flat" data-walk="llmq/flat"><summary>DuQuant, FlatQuant, OSTQuant: transforms with more freedom</summary></details>

## Does a rotation add operations to the graph? {#rotation-operations}

Often yes. Check this before you choose a rotation, because an extra operation in every layer can cost more than 4-bit math saves.

A rotation of an activation always comes as a pair: $R$ before the quantizer and its inverse $R^{-1}$ after it. Each half either **folds** into a weight matrix offline or stays in the graph as an **online** operation.

- **The inverse usually folds.** The next layer computes $W x$, so it can store $W R^{-1}$ instead. This works for any layer that mixes channels.
- **The rotation itself folds only if a linear layer wrote the tensor.** Then that layer stores $R W$. If a nonlinearity sits in between, $R \,\sigma(Wx) \neq \sigma(RWx)$, and $R$ must run at inference, on the values *before* they are quantized.

```python
import numpy as np
from scipy.linalg import hadamard
rng = np.random.default_rng(0); d = 64
W1, W2, x = rng.standard_normal((d, 32)), rng.standard_normal((48, d)), rng.standard_normal((32, 1000))
R = hadamard(d) / np.sqrt(d) * rng.choice([-1, 1], d); relu = lambda v: np.maximum(v, 0)
rel = lambda a, b: np.abs(a - b).max() / np.abs(b).max()
print(f"linear between, both halves folded : error {rel((W2 @ R.T) @ ((R @ W1) @ x), W2 @ (W1 @ x)):.0e}")
print(f"ReLU between, both halves folded   : error {rel((W2 @ R.T) @ relu((R @ W1) @ x), W2 @ relu(W1 @ x)):.0e}")
print(f"ReLU between, rotation kept online : error {rel((W2 @ R.T) @ (R @ relu(W1 @ x)), W2 @ relu(W1 @ x)):.0e}")
```

```text
linear between, both halves folded : error 9e-16
ReLU between, both halves folded   : error 1e+00
ReLU between, rotation kept online : error 7e-16
```

In a transformer, the residual stream is written by linear layers and read through an RMSNorm that commutes with rotations. Rotations there are free. The input of the down-projection comes after a nonlinearity, and queries and keys come after RoPE. Rotations there are not free.

| Method | Kind of rotation | Folded into weights | Left in the graph | Cost of the extra operations (reported) |
|---|---|---|---|---|
| **SpinQuant**, R1 and R2 only | learned, dense | residual stream (R1), value to output projection (R2) | **nothing** | none |
| **SpinQuant**, R1 to R4 | R1, R2 learned; R3, R4 Hadamard | R1, R2, and the inverse of R4 | Hadamard on queries and keys (R3, only for a quantized KV cache) and before the down-projection (R4) | about 8 % of the network latency |
| **QuaRot** | fixed random Hadamard | residual stream | Hadamard before the down-projection, on queries and keys, and across heads before the output projection | at most 7 % on the down-projection layer; the FlatQuant authors measured a 26 % slowdown overall |
| **OSTQuant** | learned rotation and scaling | residual stream, value path | Hadamard on queries and keys and before the down-projection; scaling vectors after RMSNorm | slightly slower than SpinQuant |
| **DuQuant** | block-diagonal rotation plus channel permutation | inverses only | rotation and permutation of the activations | 1.5–1.8 % with rotations only, about 9 % with the permutation |
| **FlatQuant** | learned invertible matrix, not strictly a rotation, as a Kronecker product of two small ones | inverses only | two small matrix products for each of five tensors per layer | 2.6 % of the operations; 7 % slowdown |
| **ButterflyQuant** | learned Givens rotations in a butterfly pattern | inverses only | a fast transform, $O(d \log d)$ | – |
| **QuIP#, QTIP** | random Hadamard, for the *weights* | both weight-side halves | one Hadamard before and one after **every** linear layer | needs a fast kernel; input side alone is usually enough |
| **Block rotation for MXFP4** | one small rotation per 64 or 128 channels | inverses only | one block-wise product before each quantizer | near zero once fused with the quantizer kernel; an extra memory pass if not |
| **Grouped Hadamard** (ViT) | Hadamard in groups of 64 channels | the inverse | one group-wise transform before the second MLP layer, run inside the kernel of the first | 0.7–2.3 % of the encoder latency |
| **HQ-DM** (diffusion U-Nets, convolutions included) | Hadamard on the activation only | nothing | one Hadamard before the quantizer and one after it, ahead of the integer convolution | more than 10 % faster than rotating the weights as well |
| **ConvRot** (diffusion transformers) | group-wise regular Hadamard | the inverse | runs inside a fused 4-bit linear layer | – |

SpinQuant’s authors state the difference plainly. The variant with R1 and R2 “merges rotation matrices into pre-trained weights without altering the network architecture”. For the other two: “Given that R3 and R4 are online rotation operations, meaning they cannot be absorbed into the weight matrix, we retain them as Hadamard matrices.” ([Liu et al., 2024](https://arxiv.org/abs/2405.16406)) The ConvRot authors describe the price: “the extra rotation operations bring non-negligible overhead that offsets part of the speedup” ([2025](https://arxiv.org/abs/2512.03673)).

Three practical rules follow.

1. **Look for the words “offline” and “online”.** In llm-compressor, R1 and R2 are offline and are the default. R3, R4 and QuIP’s rotations are added as run-time transforms, so your server must support them.
2. **A Hadamard needs no stored matrix; a learned rotation does.** The Hadamard takes $d \log_2 d$ additions. A dense learned rotation takes $d^2$ multiplications, so it only makes sense where it folds. That is why SpinQuant learns R1 and R2 and keeps R3 and R4 as Hadamards.
3. **Look at the exported graph.** An online rotation appears as a `MatMul` or a 1×1 `Conv` in front of a `QuantizeLinear`. If you see none, everything folded.

For CNNs the answer differs, because almost every tensor comes out of a ReLU: see [Rotations on CNNs](#rotations-on-cnns) below.

## Block-scaled FP4: contain the outliers

{% include spec.html id="fp4wa" %}

Rotations spread outliers out; block-scaled formats **contain** them. With NVFP4, every 16 consecutive values get their own FP8 scale (Chapter 2), so an outlier only coarsens the grid of the 15 values in its block, not of the whole token. That changes the calculus that drove 2023–24 research:

- **Plain PTQ goes much further.** Weights and activations of every linear layer in NVFP4, with MSE-searched block scales (Chapter 4), loses roughly a point or two on most LLMs — usable as is for many deployments, and the starting point for QAD (Chapter 11) when it is not.
- **Rotations help less, and can hurt.** On NVFP4 the gain from a Hadamard rotation is much smaller than on INT4. On MXFP4 global rotations were reported to *collapse* accuracy, because spreading energy across a whole vector destroys the locality the power-of-two block scale relies on; rotating within each 32-element block fixes it (Block Rotation, 2025). A 2026 survey calls this “the great inversion”: on block-scaled formats, transforms must be designed *with* the format.
- **Choose the scales, not just the codes.** Taking each block’s maximum as its scale is the weakest option. *Four Over Six* tries two candidate scales per block. *SOAR* derives the global and block scales together in closed form, then searches the scale used for quantizing separately from the stored FP8 scale used for reading back. Both keep standard NVFP4 kernels, so they cost nothing at run time.
- **Other FP4-specific methods** — joint optimisation of smoothing and block scales (OSFP4), residual channels that compensate block outliers within standard W4A4 kernels (ARCQuant), remapping FP4’s redundant negative zero to a useful value (RaZeR).

```python
import numpy as np, ml_dtypes as md
from scipy.linalg import hadamard
rng = np.random.default_rng(2)
FP4 = np.array(sorted({float(v) for v in np.arange(-6, 6.01, 0.25).astype(md.float4_e2m1fn)}))
to_fp4 = lambda x: FP4[np.abs(x[..., None] - FP4).argmin(-1)]
E4M3 = lambda s: s.astype(md.float8_e4m3fn).astype(np.float64)

def blockq(A, B, fp8_scale):                               # NVFP4 (B=16, FP8 scale) or MXFP4 (B=32, power of two)
    Ab = A.reshape(-1, B); m = np.abs(Ab).max(1, keepdims=True) / 6 + 1e-30
    s = E4M3(m) if fp8_scale else 2.0 ** np.ceil(np.log2(m))
    s = np.where(s == 0, 1e-30, s); return (to_fp4(np.clip(Ab / s, -6, 6)) * s).reshape(A.shape)
int4_tok = lambda A: np.round(A / (np.abs(A).max(1, keepdims=True) / 7)).clip(-7, 7) * (np.abs(A).max(1, keepdims=True) / 7)

T, d = 256, 1024
X = rng.standard_t(df=4, size=(T, d)); X[:, rng.choice(d, 8, replace=False)] *= 30
H = hadamard(d) / np.sqrt(d) * rng.choice([-1, 1], d)
H32 = np.kron(np.eye(d // 32), hadamard(32) / np.sqrt(32))  # block-diagonal rotation, one 32x32 block per MX block
sq = lambda A, Aq: 10 * np.log10((A ** 2).sum() / ((A - Aq) ** 2).sum())
for name, R in [("no rotation", np.eye(d)), ("full Hadamard", H), ("32-block Hadamard", H32)]:
    Xr = X @ R; Xr = Xr / (np.abs(Xr).max() / (6 * 448))   # NVFP4's per-tensor FP32 scale (SQNR is scale-free)
    print(f"{name:18s}: INT4/token {sq(Xr, int4_tok(Xr)):5.2f} dB | NVFP4 {sq(Xr, blockq(Xr, 16, True)):5.2f} dB | MXFP4 {sq(Xr, blockq(Xr, 32, False)):5.2f} dB")
```

```text
no rotation       : INT4/token  9.27 dB | NVFP4 22.57 dB | MXFP4 16.72 dB
full Hadamard     : INT4/token 19.02 dB | NVFP4 20.21 dB | MXFP4 18.96 dB
32-block Hadamard : INT4/token 13.88 dB | NVFP4 19.50 dB | MXFP4 19.39 dB
```

The toy reproduces the inversion. A Hadamard rotation is worth almost 10 dB to INT4 with one scale per token — and *costs* NVFP4 more than 2 dB, because the 16-value block scale was already containing the outliers and the rotation leaks their energy into every block. MXFP4, with its coarser power-of-two scale and 32-value blocks, sits in between and gains a little from either rotation here; the accuracy collapse reported for global rotations on real models involves effects (massive activations, interactions across layers) that a single synthetic tensor does not capture, and block-wise rotation is the safe choice.

<div class="lab" data-lab="rotate" id="lab-rotate"><noscript>Interactive lab: a 256-dimensional activation with adjustable outlier channels, before and after a Walsh–Hadamard rotation, with INT4, NVFP4 and MXFP4 quantization SQNR.</noscript></div>

<div class="callout hw"><span class="ct">Hardware</span>
<p>W4A4 only buys math throughput where 4-bit tensor cores exist: Blackwell (NVFP4 and MXFP4, about 2× FP8 dense throughput on B200) and AMD MI350-class (MXFP4). On Hopper, a W4A4 checkpoint must dequantize to FP8 — use W8A8 FP8 there, or W4A8 (INT4/FP4 weights, FP8 math, as in QServe) when memory is the limit.</p>
</div>

{% include recipe.html id="llm-blackwell" %}

{% include recipe.html id="llm-hopper" %}

## KV-cache quantization

{% include spec.html id="kvq" %}

At long context and large batch the KV cache, not the weights, fills GPU memory and dominates decode traffic. Quantizing it is the highest-leverage memory optimization in serving:

- **FP8 KV** (per-tensor or per-head scales) is close to free and is enabled by default in many deployments.
- **Keys and values differ.** Keys have *channel* outliers (some head dimensions are consistently large, partly from RoPE); values do not. **KIVI** (Liu et al., 2024) quantizes keys **per channel** and values **per token** to 2 bits, keeping the most recent tokens in full precision until a group fills; **KVQuant** (Hooper et al., 2024) adds pre-RoPE key quantization, non-uniform levels and dense-and-sparse outliers to reach 10-million-token contexts.
- **Rotate, then quantize below 4 bits.** **TurboQuant** (ICLR 2026) applies a random rotation to each vector, after which a fixed scalar quantizer is close to optimal without any calibration data; about 3 to 3.5 bits per value are reported usable. Support is reaching serving engines. FP8 KV remains the safe default.
- **NVFP4 KV** on Blackwell halves FP8’s footprint again — roughly doubling the context or batch that fits — with under 1 % accuracy loss reported by NVIDIA on several benchmarks; current kernels dequantize it to FP8 before the attention math.
- **Rotations** (QuaRot’s per-head Hadamard, QServe’s SmoothAttention) flatten keys so per-token 4-bit works.

```python
import numpy as np
rng = np.random.default_rng(3)
tokens, d_head = 4096, 128
K = rng.standard_normal((tokens, d_head)); K[:, [3, 17, 70]] *= 15        # key channels with outliers
V = rng.standard_normal((tokens, d_head))

def q(A, bits, axis):                                     # asymmetric, scale per row (axis=1) or per column (axis=0)
    lo, hi = A.min(axis, keepdims=True), A.max(axis, keepdims=True); n = 2 ** bits - 1
    s = (hi - lo) / n; return np.round((A - lo) / s).clip(0, n) * s + lo
sq = lambda A, Aq: 10 * np.log10((A ** 2).sum() / ((A - Aq) ** 2).sum())
for bits in (4, 2):
    print(f"{bits}-bit keys:   per-token {sq(K, q(K, bits, 1)):5.2f} dB | per-channel {sq(K, q(K, bits, 0)):5.2f} dB"
          f"   ||  values: per-token {sq(V, q(V, bits, 1)):5.2f} dB | per-channel {sq(V, q(V, bits, 0)):5.2f} dB")
```

```text
4-bit keys:   per-token 12.84 dB | per-channel 17.04 dB   ||  values: per-token 20.04 dB | per-channel 16.97 dB
2-bit keys:   per-token -1.34 dB | per-channel  2.93 dB   ||  values: per-token  6.02 dB | per-channel  2.83 dB
```

<details class="walk" id="walk-kvq" data-walk="llmq/kvq"><summary>KV-cache quantization: keys by channel, values by token</summary></details>

## Choosing a W+A scheme

| Hardware | Default | When memory-bound | When it must be smaller | Avoid |
|---|---|---|---|---|
| Hopper / MI300 | FP8 W8A8 (per-token dynamic) + FP8 KV | W4A8 (QServe-style) | INT4/FP4 weights, FP8 activations | W4A4 — no 4-bit math |
| Blackwell / MI350 | NVFP4 (or MXFP4) W4A4 + FP8 KV, QAD if needed | NVFP4 KV | FP4 weights, mixed FP8 layers via AutoQuantize | global rotations with MXFP4 |
| Ampere / CPUs / NPUs | SmoothQuant INT8 W8A8 | INT4 weights | — | INT4 activations without transforms |
| Integer-only edge silicon | rotation (SpinQuant) + INT4/INT8 | — | — | dynamic scales if unsupported |

<div class="callout ponder"><span class="ct">Open question</span>
<p>Massive activations are not noise — models use them as attention sinks and biases. Every method here works around them. Would a model trained with an explicit, separate sink mechanism (and no massive activations) quantize to 4 bits with plain round-to-nearest?</p>
</div>

## Crossing over: these methods on CNNs and ViTs

The methods of this chapter were designed for a specific illness: a few activation channels that are tens of times larger than the rest. Before borrowing one, check whether your network has it.

- **CNNs mostly do not.** BatchNorm fixes the variance of every channel and ReLU removes one side, so activation channels stay within a small factor of each other. The CNN problem sits in the *weights* of depthwise layers ([Chapter 6](06_classic_ptq.md)).
- **Vision transformers do.** They have LayerNorm, attention and residual streams, and they develop outlier channels like an LLM.
- **Modern CNNs sit in between.** ConvNeXt has LayerNorm and GELU. Treat it as a ViT when you choose a quantizer.

We quantized the activations of two CNNs to 4 bits in four ways. The weights stay in FP32, except in the SmoothQuant row, where they are INT8 because the method rescales them. The first and last layers get 8-bit activations. So this isolates the activation side.

{% include xres.html rows="a4-static,a4-smoothquant,a4-hadamard,a4-nvfp4-style" cap="Four-bit activations on CNNs" %}

**None of the outlier methods clearly beat a plain static range.** On ResNet-18 the four ended between {{ site.data.crossover.resnet18.rows["a4-smoothquant"].top1 }} % and {{ site.data.crossover.resnet18.rows["a4-nvfp4-style"].top1 }} % top-1. On MobileNetV2 the rotation ({{ site.data.crossover.mobilenetv2.rows["a4-hadamard"].top1 }} %) and the FP4 blocks ({{ site.data.crossover.mobilenetv2.rows["a4-nvfp4-style"].top1 }} %) lost clearly to plain INT4 ({{ site.data.crossover.mobilenetv2.rows["a4-static"].top1 }} %).

| Method | Designed for | On CNNs | On ViTs |
|---|---|---|---|
| SmoothQuant | W8A8 | little to move at INT8. Cross-layer equalization covers the need | useful at W8A8. At W4A4 it trailed Hadamard rotations by 4 to 23 points on seven models (reported, 2026) |
| Hadamard rotation (QuaRot) | W4A4 | destroys the one-sidedness of ReLU: outputs become signed, so an unsigned grid can no longer be used. Rotate back before every BatchNorm and nonlinearity | the strongest INT4 option in recent work |
| Learned rotation (SpinQuant) | W4A4 | same objection, except on linear bottlenecks, where it folds: see [Rotations on CNNs](#rotations-on-cnns) | possible, more work |
| Block-scaled FP4 (NVFP4) | W4A4 | works by containment. Needs a matrix-multiply engine that supports it, so pointwise layers fit and depthwise ones do not | good fit on Blackwell |
| Per-token dynamic scale | A8, A4 | the counterpart is a per-image scale; most NPUs do not allow it | natural |
| KV-cache quantization | K8 to K2 | nothing to cache. The nearest relative is quantized state in streaming audio CNNs | only in vision-language decoders |

One detail decides whether a rotation works at all on ReLU networks. The first row of a Hadamard matrix is all ones, so it adds up the whole vector. Post-ReLU values are all positive, and their sum becomes one huge coefficient: the rotation *creates* an outlier. Random sign flips before the rotation remove the problem (that is the “random” in “random Hadamard” above). A 2026 study found the same effect after GELU in vision transformers, and fixes it by rotating in groups of 64 channels. We made this mistake in our first run of the experiment above: ResNet-18 agreed with its FP32 original on 27.5 % of the images without the signs, and on {{ site.data.crossover.resnet18.rows["a4-hadamard"].agree }} % with them.

```python
import numpy as np
from scipy.linalg import hadamard
rng = np.random.default_rng(0); d = 256
x = np.maximum(rng.standard_normal((2000, d)), 0); H = hadamard(d) / np.sqrt(d); D = rng.choice([-1, 1], d)
def err(v):                                                          # one static 4-bit scale for the whole tensor, best clip
    m = np.abs(v).max(); return min(((np.clip(np.round(v / (m * c / 7)), -8, 7) * m * c / 7 - v) ** 2).mean() for c in np.linspace(.05, 1, 60)) / (v ** 2).mean()
for n, v in (("no rotation, signed grid", x), ("Hadamard", x @ H), ("random signs + Hadamard", (x * D) @ H)):
    print(f"{n:26s} max / rms {np.abs(v).max() / np.sqrt((v ** 2).mean()):5.1f}   relative error {err(v):.4f}")
```

```text
no rotation, signed grid   max / rms   6.7   relative error 0.0129
Hadamard                   max / rms  11.6   relative error 0.0990
random signs + Hadamard    max / rms   4.9   relative error 0.0120
```

### Rotations on CNNs

**You can use them, but in most positions they add operations.** The rule is the one from [above](#rotation-operations): a rotation folds only where a linear layer wrote the tensor. Fold BatchNorm first, then look at what sits between two convolutions.

| Position in the network | Example | Rotation folds? | Inverse folds? | Extra operations |
|---|---|---|---|---|
| Linear bottleneck: projection → (add) → expansion | MobileNetV2, MobileNetV3, EfficientNet | yes | yes | **0** |
| ReLU, then a standard or pointwise convolution | every convolution in a ResNet after the first | no | yes | 1 per layer |
| The same tensor, quantized *before* its ReLU | the scheme of Chmiel et al. below | yes, into convolution and BatchNorm | no, the ReLU comes next | 1 per layer |
| ReLU, then a depthwise convolution | MobileNet, EfficientNet | no | no, a depthwise layer cannot mix channels | 2 per layer |
| Shortcut with a ReLU after the addition | ResNet stages | no | yes | 1 per reading layer |

The bottleneck case is a true counterpart of the residual stream in an LLM: only linear layers write to it, and only pointwise convolutions read it. All convolutions of a stage must share one rotation, because the shortcut adds their outputs.

An online rotation in a CNN is a 1×1 convolution with $C \times C$ weights, or a fast Hadamard transform. Whether that is cheap depends on the layer it helps:

```python
import math
# per output position: layer multiply-adds, additions of a fast Hadamard, multiply-adds of a dense learned rotation
for name, c, macs, times in (("LLM down-projection, 11008 -> 4096", 11008, 11008 * 4096, 1), ("ResNet-18 3x3, 512 -> 512", 512, 9 * 512 * 512, 1), ("ResNet-50 1x1, 2048 -> 512", 2048, 2048 * 512, 1),
                             ("MobileNetV2 projection, 144 -> 24", 144, 144 * 24, 1), ("MobileNetV2 depthwise 3x3, 144", 144, 9 * 144, 2)):
    print(f"{name:36s} fast Hadamard {times * c * math.log2(c) / macs:7.1%}   dense {times * c * c / macs:7.0%}")
```

```text
LLM down-projection, 11008 -> 4096   fast Hadamard    0.3%   dense    269%
ResNet-18 3x3, 512 -> 512            fast Hadamard    0.2%   dense     11%
ResNet-50 1x1, 2048 -> 512           fast Hadamard    2.1%   dense    400%
MobileNetV2 projection, 144 -> 24    fast Hadamard   29.9%   dense    600%
MobileNetV2 depthwise 3x3, 144       fast Hadamard  159.3%   dense   3200%
```

A fast Hadamard is almost free in front of a wide 3×3 convolution. In a MobileNet it costs a third of a projection layer, and more than the whole depthwise layer.

There is a second cost on integer hardware. The rotation runs *before* the 4-bit quantizer, so its input must still be 8 or 16 bits wide, and its sums need a wider accumulator. Many NPUs have no Hadamard operator and would run it as a 1×1 convolution with ±1 weights.

**What we measured on MobileNetV2.** We folded a rotation into all seven bottleneck streams. The network kept its {{ site.data.cnn_rotations.ops[1] }} modules, and its FP32 outputs changed by about one part in a million, which is rounding noise. Then we quantized activations to 4 bits (weights in FP32, 1,000 Imagenette images, original network {{ site.data.crossover.mobilenetv2.rows.fp32.top1 }} %):

| 4-bit activations in | Rotation | Top-1 | Agreement with FP32 | Extra operations |
|---|---|---|---|---|
| Only the bottlenecks at 4 bits | no rotation | {{ site.data.cnn_rotations.rows["bottleneck A4, plain"].top1 | round: 1 }} % | {{ site.data.cnn_rotations.rows["bottleneck A4, plain"].agree | round: 1 }} % | {{ site.data.cnn_rotations.rows["bottleneck A4, plain"].extra_ops }} |
|  | Hadamard, folded (three random draws) | {{ site.data.cnn_rotations.rows["bottleneck A4, folded Hadamard"].top1 | round: 1 }} / {{ site.data.cnn_rotations.rows["bottleneck A4, folded Hadamard, seed 1"].top1 | round: 1 }} / {{ site.data.cnn_rotations.rows["bottleneck A4, folded Hadamard, seed 2"].top1 | round: 1 }} % | {{ site.data.cnn_rotations.rows["bottleneck A4, folded Hadamard"].agree | round: 1 }} / {{ site.data.cnn_rotations.rows["bottleneck A4, folded Hadamard, seed 1"].agree | round: 1 }} / {{ site.data.cnn_rotations.rows["bottleneck A4, folded Hadamard, seed 2"].agree | round: 1 }} % | 0 |
|  | learned, folded | {{ site.data.cnn_rotations.rows["bottleneck A4, folded learned"].top1 | round: 1 }} % | {{ site.data.cnn_rotations.rows["bottleneck A4, folded learned"].agree | round: 1 }} % | {{ site.data.cnn_rotations.rows["bottleneck A4, folded learned"].extra_ops }} |
| Every layer at 4 bits | no rotation | {{ site.data.cnn_rotations.rows["all A4, plain"].top1 | round: 1 }} % | {{ site.data.cnn_rotations.rows["all A4, plain"].agree | round: 1 }} % | {{ site.data.cnn_rotations.rows["all A4, plain"].extra_ops }} |
|  | Hadamard on the bottlenecks, folded | {{ site.data.cnn_rotations.rows["all A4, folded Hadamard"].top1 | round: 1 }} % | {{ site.data.cnn_rotations.rows["all A4, folded Hadamard"].agree | round: 1 }} % | {{ site.data.cnn_rotations.rows["all A4, folded Hadamard"].extra_ops }} |
|  | learned on the bottlenecks, folded | {{ site.data.cnn_rotations.rows["all A4, folded learned"].top1 | round: 1 }} % | {{ site.data.cnn_rotations.rows["all A4, folded learned"].agree | round: 1 }} % | {{ site.data.cnn_rotations.rows["all A4, folded learned"].extra_ops }} |
|  | learned and folded, plus online before projections | {{ site.data.cnn_rotations.rows["all A4, folded learned + online before projections"].top1 | round: 1 }} % | {{ site.data.cnn_rotations.rows["all A4, folded learned + online before projections"].agree | round: 1 }} % | {{ site.data.cnn_rotations.rows["all A4, folded learned + online before projections"].extra_ops }} |
|  | online before projections | {{ site.data.cnn_rotations.rows["all A4, online before projections"].top1 | round: 1 }} % | {{ site.data.cnn_rotations.rows["all A4, online before projections"].agree | round: 1 }} % | {{ site.data.cnn_rotations.rows["all A4, online before projections"].extra_ops }} |
|  | online before depthwise layers | {{ site.data.cnn_rotations.rows["all A4, online before depthwise"].top1 | round: 1 }} % | {{ site.data.cnn_rotations.rows["all A4, online before depthwise"].agree | round: 1 }} % | {{ site.data.cnn_rotations.rows["all A4, online before depthwise"].extra_ops }} |

- **The free rotation is safe, and a learned one may help a little.** A random Hadamard changed nothing. A rotation learned per stage, in the manner of SpinQuant’s R1, gained one to two points in both settings. That is below the three points we treat as certain on 1,000 images, so take it as a reason to try, not as a result.
- **Online rotations after ReLU6 cost operations and accuracy.** They turn one-sided values into signed ones, and the tensor had no outlier channels to spread in the first place.

The baseline differs slightly from the table above because this script draws its own calibration sample.

**Per method:**

| Method | Works on a CNN? | Extra operations |
|---|---|---|
| SpinQuant R1 (learned, folded) | on linear bottlenecks only; ResNet has no such place | none |
| SpinQuant R2, R3 | no counterpart: they belong to attention | – |
| SpinQuant R4, QuaRot’s online Hadamard | yes, before any standard or pointwise convolution | 1 per layer |
| QuaRot’s folded Hadamard | on linear bottlenecks only | none |
| OSTQuant | rotation as SpinQuant R1; its scaling folds through a ReLU (not ReLU6), which is [cross-layer equalization](06_classic_ptq.md) | none for these two parts |
| DuQuant, block rotation, grouped Hadamard | yes, and small groups suit narrow layers | 1 per layer; group-wise 1×1 convolution |
| FlatQuant | yes, but for 144 channels its two 12×12 matrices cost as much as the 144 → 24 projection itself | 2 small products per layer |
| QuIP# | yes, if the rotation mixes channels only and not kernel positions | 2 per layer |

#### What the papers say

Rotations are older in CNNs than in LLMs, under other names. They do work there, but for other goals than 4-bit PTQ.

| Work | Network | What is rotated | Effective? | Extra operations |
|---|---|---|---|---|
| RBNN, Rotated Binary Neural Network (Lin et al., NeurIPS 2020) | ResNet-18, ResNet-34, ImageNet, 1-bit | weights, during training | **yes**: 59.9 % top-1 against 58.1 % for IR-Net on ResNet-18 (reported) | none: only the binary weights ship |
| Feature Map Transform Coding (Chmiel et al., 2019) | ResNet, MobileNetV2, Inception, ImageNet | activations, by PCA over channels | **yes, for compression**: about 40 % less memory traffic than 8 bits without accuracy loss (reported) | one 1×1 convolution per layer, and an entropy coder |
| HQ-DM (Mao et al., 2025) | diffusion U-Nets with convolutions, W4A4 | activations, by Hadamard | **yes, with training**: Inception Score 12.8 % above the previous best (reported) | two per layer |
| Grouped Hadamard (Yang et al., 2026) | vision transformers, W4A4 | activations | **mixed**: a full-width Hadamard gained 1.1 points on DeiT-S and lost 4.7 on ViT-S; the grouped version improved all 28 cases (reported) | one per block |
| This chapter | ResNet-18, MobileNetV2, A4 | activations | **not clearly**: one to two points with a learned, folded rotation; losses with online ones | 0, or 1 to 2 per layer |

On the question of extra operations, the CNN authors reached the same conclusions as the algebra above:

> “It may be not appropriate to apply our rotation to the activation vector since it will add the computation in the inference.”
> — [Lin et al., 2020](https://arxiv.org/abs/2009.13055), on why RBNN rotates weights only

> “For 1 × 1 convolutions the overhead is higher: the transformation requires as much computation as the convolution itself. […] In the case of grouped convolutions, it is impossible to fold the transformation inside the convolution.”
> — [Chmiel et al., 2019](https://arxiv.org/abs/1905.10830)

And on whether it helps:

> “[…] rotations turn out to be unstable: they help some models and lose much accuracy on others.”
> — [Yang et al., 2026](https://arxiv.org/abs/2611.37100), on vision transformers

**Why the goal matters.** Transform coding wants to *concentrate* the energy in a few channels, because its entropy coder then spends few bits on the rest. PCA does that. Quantization with one shared 4-bit scale wants the opposite: energy spread evenly, so that no channel sets the range. BatchNorm has already done most of that work in a CNN. A success of the first kind is therefore no evidence for the second.

**What is missing.** We found no published test of QuaRot- or SpinQuant-style rotations for 4-bit PTQ on ReLU CNNs such as ResNet or MobileNet. Our own runs are small. That makes it an open question worth a proper experiment, not a settled “no”. If you want to try one, start with the free case: rotate the bottlenecks of a MobileNet or EfficientNet, and check that the exported graph has not grown. `tools/cnn_rotations.py` in this repository does exactly that.

**The direction back.** Two CNN habits help LLM work on fixed-function hardware. First, a *static* activation range per tensor is what an NPU needs, and decades of CNN calibration (percentile, MSE, moving average) apply once a rotation has removed the outliers. Second, unsigned grids: any activation after a ReLU or squared-ReLU has only one sign, and using a signed grid for it wastes one bit.

## Key Takeaways

- Activation outliers sit on input channels, which a GEMM contracts over — so per-channel activation scales are impossible.
- SmoothQuant migrates outlier magnitude into the weights with a per-channel scale folded into the LayerNorm; α ≈ 0.5.
- ZeroQuant set the standard: per-token dynamic activations, group-wise weights, fused kernels; RPTQ reorders channels into groups.
- OmniQuant, SpinQuant, DuQuant/FlatQuant/OSTQuant learn clipping and transforms; QuaRot rotates with Hadamards using computational invariance.
- Block-scaled FP4 contains outliers within 16/32-value blocks; on NVFP4, rotations matter much less, and on MXFP4 only block-wise rotations are safe.
- A rotation is free only where both halves fold into linear layers. SpinQuant with R1 and R2 adds nothing; QuaRot, DuQuant, FlatQuant and QuIP# add operations. In a CNN only linear bottlenecks fold, and only a learned rotation showed a (small) gain there.
- KV caches: FP8 is near-free; keys want per-channel (or rotated) quantization, values per-token.
- Check for outlier channels before borrowing an outlier method. ViTs and ConvNeXt have them; BatchNorm CNNs mostly do not.

## Check Yourself

<details class="check"><summary>SmoothQuant changes X and W. Why is the model output unchanged, and where does the division by s go?</summary>
<p>$(X\operatorname{diag}(s)^{-1})(\operatorname{diag}(s)\,W) = XW$ for any positive $s$. The division is folded into the preceding LayerNorm/RMSNorm weight (and bias), which already multiplies each channel, so nothing extra runs at inference.</p></details>
<details class="check"><summary>Why does a random Hadamard rotation reduce INT4 activation error but leave FP16 outputs unchanged?</summary>
<p>It is orthogonal: $(XQ)(Q^\top W) = XW$ and $\Vert XQ\Vert = \Vert X\Vert$. But it spreads each outlier channel’s energy over all channels, lowering the per-token maximum relative to the RMS (kurtosis → 3), so the absmax INT4 grid wastes far fewer levels.</p></details>
<details class="check"><summary>Which tensors in QuaRot need an online Hadamard, and why can’t it be folded?</summary>
<p>The input to the MLP down-projection (it is a product of two activations after SwiGLU, not a linear function of the residual stream) and the keys/values (they must be stored rotated in the KV cache and the rotation must survive RoPE and the softmax path). Rotations on the residual stream itself fold into the weights.</p></details>
<details class="check"><summary>Why might a global rotation hurt MXFP4 but help INT4 per-token?</summary>
<p>INT4 per-token has one scale per token: spreading an outlier over all channels lowers that scale and helps everyone. MXFP4 has one power-of-two scale per 32 values: without rotation, an outlier only hurts its own block; a global rotation leaks its energy into every block, raising all block scales, and the coarse power-of-two scale cannot track the result.</p></details>
<details class="check"><summary>Why does KIVI quantize keys per channel but values per token?</summary>
<p>Keys have a few channels that are consistently large across tokens (channel outliers), so a per-channel scale fits them; values have no such structure but vary by token, and the attention output is a per-token weighted sum of values, so per-token error control is what matters.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| LLM.int8() | Dettmers et al., 2022 | [arXiv:2208.07339](https://arxiv.org/abs/2208.07339) | Outlier features |
| Massive Activations in Large Language Models | Sun et al., 2024 | [arXiv:2402.17762](https://arxiv.org/abs/2402.17762) | Massive activations as biases |
| SmoothQuant | Xiao et al., ICML 2023 | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) | Migration |
| ZeroQuant | Yao et al., NeurIPS 2022 | [arXiv:2206.01861](https://arxiv.org/abs/2206.01861) | Per-token dynamic, LKD |
| ZeroQuant-V2 | Yao et al., 2023 | [arXiv:2303.08302](https://arxiv.org/abs/2303.08302) | Low-rank compensation |
| RPTQ | Yuan et al., 2023 | [arXiv:2304.01089](https://arxiv.org/abs/2304.01089) | Reorder-based grouping |
| Atom | Zhao et al., MLSys 2024 | [arXiv:2310.19102](https://arxiv.org/abs/2310.19102) | Reordering + mixed precision |
| OmniQuant | Shao et al., ICLR 2024 | [arXiv:2308.13137](https://arxiv.org/abs/2308.13137) | LWC + LET |
| SliceGPT | Ashkboos et al., ICLR 2024 | [arXiv:2401.15024](https://arxiv.org/abs/2401.15024) | Computational invariance |
| QuaRot | Ashkboos et al., NeurIPS 2024 | [arXiv:2404.00456](https://arxiv.org/abs/2404.00456) | Hadamard rotations, W4A4KV4 |
| SpinQuant | Liu et al., ICLR 2025 | [arXiv:2405.16406](https://arxiv.org/abs/2405.16406) | Learned rotations |
| DuQuant | Lin et al., NeurIPS 2024 | [arXiv:2406.01721](https://arxiv.org/abs/2406.01721) | Rotation and permutation, and what they cost at run time |
| FlatQuant | Sun et al., 2024 | [arXiv:2410.09426](https://arxiv.org/abs/2410.09426) | Learned affine transforms |
| OSTQuant | Hu et al., ICLR 2025 | [arXiv:2501.13987](https://arxiv.org/abs/2501.13987) | Orthogonal + scaling transforms |
| QServe (W4A8KV4) | Lin et al., MLSys 2025 | [arXiv:2405.04532](https://arxiv.org/abs/2405.04532) | W4A8, SmoothAttention |
| Block Rotation is All You Need for MXFP4 Quantization | 2025 | [arXiv:2511.04214](https://arxiv.org/abs/2511.04214) | Block-wise rotation for MXFP4 |
| ARCQuant | 2026 | [arXiv:2601.07475](https://arxiv.org/abs/2601.07475) | Augmented residual channels for NVFP4 |
| OSFP4 | 2026 | [arXiv:2610.08231](https://arxiv.org/abs/2610.08231) | Joint smoothing + block-scale optimisation |
| RaZeR | 2025 | [arXiv:2501.04052](https://arxiv.org/abs/2501.04052) | Redundant-zero remapping for NVFP4 |
| Transforms for LLM Quantization: the Great Inversion | 2026 | [arXiv:2608.25188](https://arxiv.org/abs/2608.25188) | Transforms vs block-scaled formats |
| KIVI | Liu et al., ICML 2024 | [arXiv:2402.02750](https://arxiv.org/abs/2402.02750) | Per-channel keys, per-token values |
| KVQuant | Hooper et al., NeurIPS 2024 | [arXiv:2401.18079](https://arxiv.org/abs/2401.18079) | Pre-RoPE keys, non-uniform KV |
| Optimizing Inference for Long Context and Large Batch Sizes with NVFP4 KV Cache | NVIDIA, 2025 | [developer.nvidia.com](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/) | NVFP4 KV accuracy and capacity |
| Transforms for LLM Quantization: The Great Inversion | 2026 | [arXiv:2608.25188](https://arxiv.org/abs/2608.25188) | Survey of 43 transforms by run-time cost |
| FPTQuant | 2025 | [arXiv:2506.04985](https://arxiv.org/abs/2506.04985) | Which rotations of SpinQuant, QuaRot and OSTQuant stay online |
| ButterflyQuant | 2025 | [arXiv:2509.09679](https://arxiv.org/abs/2509.09679) | Learned butterfly rotations |
| ConvRot | 2025 | [arXiv:2512.03673](https://arxiv.org/abs/2512.03673) | Group-wise rotation inside a 4-bit linear layer |
| Production-Ready MXFP4 Online Rotation | AMD, 2026 | [blog](https://rocm.blogs.amd.com/software-tools-optimization/mxfp4-fused-rotation/README.html) | Online block rotation fused with the quantizer |
| Rotated Binary Neural Network (RBNN) | Lin et al., NeurIPS 2020 | [arXiv:2009.13055](https://arxiv.org/abs/2009.13055) | Rotating CNN weights before binarization |
| Feature Map Transform Coding for Energy-Efficient CNN Inference | Chmiel, Baskin et al., 2019 | [arXiv:1905.10830](https://arxiv.org/abs/1905.10830) | PCA rotation of CNN activations, and where it folds |
| HQ-DM | Mao et al., 2025 | [arXiv:2512.05746](https://arxiv.org/abs/2512.05746) | Hadamard on activations ahead of integer convolutions |
| Localizing and Fixing the Instability of Hadamard Rotations on 4-bit Vision Transformers | 2026 | [arXiv:2611.37100](https://arxiv.org/abs/2611.37100) | SmoothQuant against rotations on ViTs at W4A4 |
| Four Over Six | 2025 | [arXiv:2512.02010](https://arxiv.org/abs/2512.02010) | Two candidate block scales |
| SOAR | 2026 | [arXiv:2605.12245](https://arxiv.org/abs/2605.12245) | Joint scale optimisation for NVFP4 |
| TurboQuant | ICLR 2026 | [arXiv:2504.19874](https://arxiv.org/abs/2504.19874) | Rotation-based online vector quantization |

---

**Next:** [Chapter 9 — Mixed Precision & Sensitivity](09_mixed_precision.md) — not every layer deserves the same format; how to measure which ones do and spend bits accordingly.

[← Back to Contents](./README.md)
