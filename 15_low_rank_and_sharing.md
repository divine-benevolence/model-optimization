---
title: "Low-Rank, Clustering & Palettization"
description: "Removing redundancy by sharing instead of zeroing: SVD and activation-aware factorisation (ASVD, SVD-LLM), Tucker and CP decomposition of convolutions, low-rank branches that absorb quantization outliers (SVDQuant, LQER), and weight clustering, palettization and Huffman coding (Deep Compression, Core ML)."
techniques: [svd, tensordec, lrquant, palett]
related:
  - { id: math, why: "SVD, Eckart–Young and tensor decompositions." }
  - { id: vision, why: "The CNNs and diffusion models these methods target." }
---

[← Back to Contents](./README.md)

# Low-Rank, Clustering & Palettization

> **The one-sentence version:** Trained weight matrices are far from random — their singular values decay and their values cluster — so you can store a few factors instead of the matrix, or a small palette plus short indices instead of every value, and the best modern variants use the low-rank part to soak up exactly the outliers that quantization cannot handle.

Pruning removes weights; quantization shortens them. This chapter’s techniques **share** them: a rank-$k$ factorisation reuses $k$ basis vectors across every row, a palette reuses $2^b$ values across every weight, entropy coding reuses short codes for common indices. They are older than most of this atlas — Deep Compression is from 2015 — and newly relevant because two of them turned out to be the missing piece for 4-bit diffusion models and for weight palettes on Apple silicon.

## Rank and energy

The Eckart–Young theorem says the best rank-$k$ approximation of $W$ in Frobenius norm is its truncated SVD $U_k\Sigma_kV_k^\top$, with error $\sqrt{\sum_{i>k}\sigma_i^2}$. Storing $U_k\Sigma_k$ ($m\times k$) and $V_k^\top$ ($k\times n$) costs $k(m+n)$ instead of $mn$, so factorisation only saves parameters and FLOPs when

$$k < \frac{mn}{m+n}\qquad (\text{for a square } d\times d \text{ matrix: } k < d/2).$$

LLM weight matrices are *not* very low-rank — their spectra decay slowly — so plain SVD loses accuracy fast. The question that drove 2023–25 work was: which error should the truncation minimise?

## SVD and activation-aware factorisation

{% include spec.html id="svd" %}

Truncating the SVD of $W$ minimises $\Vert W - \hat W\Vert$, but the network cares about $\Vert WX - \hat WX\Vert$ (Chapter 7 again). **ASVD** (Yuan et al., 2023) scales the input channels of $W$ by activation magnitudes before the SVD and unscales after, so channels with large activations are preserved. **SVD-LLM** (Wang et al., 2024) makes it exact: whiten with the Cholesky factor $S$ of $XX^\top = SS^\top$, truncate the SVD of $WS$, and map back — then each discarded singular value corresponds *exactly* to the output error it causes.

```python
import numpy as np
rng = np.random.default_rng(0)
m, n, N = 512, 512, 4096
U, _ = np.linalg.qr(rng.standard_normal((m, m))); V, _ = np.linalg.qr(rng.standard_normal((n, n)))
W = (U * np.linspace(1, 0.1, m) ** 1.5) @ V.T                              # slowly decaying spectrum, like LLM weights
X = rng.standard_normal((n, N)) * np.exp(rng.uniform(-1.5, 1.5, (n, 1)))   # input channels of very different scale
Y = W @ X; err = lambda Wk: np.linalg.norm(Y - Wk @ X) ** 2 / np.linalg.norm(Y) ** 2

def trunc(M, k):
    u, s, vt = np.linalg.svd(M, full_matrices=False); return (u[:, :k] * s[:k]) @ vt[:k]
a = np.abs(X).mean(1)                                                      # ASVD-style activation scale
S = np.linalg.cholesky(X @ X.T / N + 1e-6 * np.eye(n))                     # SVD-LLM whitening
print(f"break-even rank for {m}x{n}: k < {m * n // (m + n)}")
for k in (64, 128, 192):
    plain = trunc(W, k)
    asvd = trunc(W * a, k) / a
    svdllm = trunc(W @ S, k) @ np.linalg.inv(S)
    print(f"k={k:3d} ({k * (m + n) / (m * n):.0%} params): output error  SVD {err(plain):.3f} | ASVD {err(asvd):.3f} | SVD-LLM {err(svdllm):.3f}")
```

```text
break-even rank for 512x512: k < 256
k= 64 (25% params): output error  SVD 0.622 | ASVD 0.370 | SVD-LLM 0.360
k=128 (50% params): output error  SVD 0.364 | ASVD 0.139 | SVD-LLM 0.132
k=192 (75% params): output error  SVD 0.194 | ASVD 0.051 | SVD-LLM 0.048
```

Even with whitening, LLM factorisation alone buys modest compression (10–30 % of parameters) before quality falls; its value is in **combination** — with quantization of the factors, with a short LoRA-style recovery, and as the low-rank branch below.

<figure class="algo" data-intro="SVD-LLM’s truncation-aware whitening for one linear layer.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Activation-whitened SVD (SVD-LLM)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>W (m × n), calibration activations X (n × N), target rank k</div>
<ol class="algo-lines">
<li data-note="Input covariance. The output error of any approximation Ŵ is ‖(W − Ŵ)X‖², which only depends on X through XXᵀ.">C ← X Xᵀ / N</li>
<li data-note="Whitening factor: C = S Sᵀ (Cholesky). Then ‖(W − Ŵ)X‖² ∝ ‖(W − Ŵ)S‖²_F.">S ← chol(C)</li>
<li data-note="Ordinary SVD, but of the whitened matrix: each singular value now measures the output error of discarding it.">U Σ Vᵀ ← SVD(W S)</li>
<li data-note="Keep the top k; the discarded σ’s sum to exactly the output error (Eckart–Young in the whitened space).">W S ≈ U_k Σ_k V_kᵀ</li>
<li data-note="Map back: two thin matrices replace W. They can be quantized, and a short LoRA-style update recovers further.">A ← U_k Σ_k^½ (m × k) ;  B ← Σ_k^½ V_kᵀ S⁻¹ (k × n)</li>
</ol>
<div class="algo-sig"><b>out</b>W ≈ A B with k(m + n) parameters</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

<div class="lab" data-lab="svd" id="lab-svd"><noscript>Interactive lab: Rebuild a face, a tablecloth and noise from a few singular vectors, and see when factors stop saving space.</noscript></div>

<details class="walk" id="walk-svd" data-walk="prune/svd"><summary>Truncated SVD: one large matrix becomes two thin ones</summary></details>

## Tucker and CP decomposition of convolutions

{% include spec.html id="tensordec" %}

A convolution kernel is a 4-D tensor $K \in \mathbb{R}^{C_\text{out}\times C_\text{in}\times k\times k}$. **Tucker-2** decomposition factors the two channel modes, $K \approx \mathcal{G}\times_1 U\times_2 V$, which becomes a chain of three cheaper convolutions: a 1×1 conv reducing $C_\text{in}\to R_2$, a $k\times k$ core conv $R_2\to R_1$, and a 1×1 conv expanding $R_1\to C_\text{out}$ (Kim et al., 2016). **CP** decomposition goes further, into rank-1 terms: 1×1, $k\times 1$ depthwise, $1\times k$ depthwise, 1×1 (Lebedev et al., 2015) — the structure depthwise-separable architectures later built in by design (Chapter 16).

```python
import numpy as np
rng = np.random.default_rng(1)
Co, Ci, k = 256, 256, 3
base = rng.standard_normal((64, 64, k, k))                                  # kernel with genuine channel structure
A, B = rng.standard_normal((Co, 64)), rng.standard_normal((Ci, 64))
K = np.einsum("oa,ib,abxy->oixy", A, B, base); K /= K.std()
K += 0.25 * rng.standard_normal((Co, Ci, k, k))                             # plus unstructured detail

def tucker2(K, r_out, r_in):                                               # HOSVD on the two channel modes
    U = np.linalg.svd(K.reshape(Co, -1), full_matrices=False)[0][:, :r_out]
    V = np.linalg.svd(K.transpose(1, 0, 2, 3).reshape(Ci, -1), full_matrices=False)[0][:, :r_in]
    G = np.einsum("oixy,or,is->rsxy", K, U, V)
    return np.einsum("rsxy,or,is->oixy", G, U, V)
H = W_ = 56
dense_flops = Co * Ci * k * k * H * W_
for r in (32, 64, 96):
    rel = np.linalg.norm(K - tucker2(K, r, r)) / np.linalg.norm(K)
    flops = (Ci * r + r * r * k * k + r * Co) * H * W_                    # 1x1 in, kxk core, 1x1 out
    print(f"Tucker-2 rank {r:3d}: relative kernel error {rel:.3f}, FLOPs {flops / dense_flops:5.1%} of the dense conv")
```

```text
Tucker-2 rank  32: relative kernel error 0.664, FLOPs  4.3% of the dense conv
Tucker-2 rank  64: relative kernel error 0.230, FLOPs 11.8% of the dense conv
Tucker-2 rank  96: relative kernel error 0.214, FLOPs 22.4% of the dense conv
```

<details class="walk" id="walk-tensordec" data-walk="prune/tensordec"><summary>Tucker and CP: a convolution becomes a chain of small ones</summary></details>

## Low-rank plus quantization

{% include spec.html id="lrquant" %}

Here the two ideas meet. Quantization fails on **outliers** — a few large rows, columns or values set the scale. Outliers concentrate energy in a few directions, which is exactly what a low-rank approximation captures. So split the weight:

$$W \approx \underbrace{L_1 L_2}_{\text{rank } r,\ 16\text{-bit}} + \underbrace{Q\big(W - L_1 L_2\big)}_{4\text{-bit}}.$$

The residual has no outliers and quantizes well; the branch is small ($r = 16$–$32$). **LQER** (Zhang et al., 2024) fits the branch to the activation-weighted quantization error. **SVDQuant** (Li et al., 2024) goes further for W4A4: it first *smooths* activation outliers into the weights (SmoothQuant, Chapter 8), then removes the now-heavy-tailed weight’s top singular components into the 16-bit branch, so both 4-bit operands are well behaved. Its **Nunchaku** engine fuses the low-rank branch into the 4-bit kernel; without fusion, the branch’s extra memory traffic eats the speed-up. SVDQuant reported 4-bit FLUX.1 (12 B) at visual quality close to BF16, with 3.5× less memory and about 3× speed-up over a 4-bit weight-only baseline on a laptop RTX 4090.

<figure class="algo" data-intro="SVDQuant for one linear layer of a diffusion transformer.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">SVDQuant: smooth, then absorb outliers in a low-rank branch</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>W, calibration X, rank r (16–32), 4-bit format (INT4 or NVFP4)</div>
<ol class="algo-lines">
<li data-note="Migrate activation outliers into the weights with a per-channel scale (SmoothQuant). Activations become 4-bit friendly; weights become harder.">λ ← smooth(X, W) ;  X̂ ← X diag(λ)⁻¹ ;  Ŵ ← diag(λ) W</li>
<li data-note="The weight’s outliers now dominate its top singular directions; take them out at 16 bits.">L₁ L₂ ← SVD_r(Ŵ)</li>
<li data-note="The residual is outlier-free and quantizes to 4 bits with small error.">R ← Q₄(Ŵ − L₁ L₂)</li>
<li data-note="Inference: two paths that share the input — fused into one kernel so X̂ is read once.">Y ← Q₄(X̂) R + (X̂ L₁) L₂ <i>▷ fused kernel</i></li>
</ol>
<div class="algo-sig"><b>out</b>W4A4 layer with a 16-bit rank-r side branch</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

```python
import numpy as np
rng = np.random.default_rng(2)
m = n = 1024
W = rng.standard_normal((m, n)) * 0.02
u, v = rng.standard_normal((m, 4)), rng.standard_normal((4, n))
W += 0.15 * (u @ v) / 2                                                   # a few dominant directions -> outliers
def q4(M):                                                                  # INT4, per output channel
    s = np.abs(M).max(1, keepdims=True) / 7; return np.round(M / s).clip(-7, 7) * s
def svd_r(M, r):
    U, S, Vt = np.linalg.svd(M, full_matrices=False); return (U[:, :r] * S[:r]) @ Vt[:r]
rel = lambda Wh: np.linalg.norm(W - Wh) / np.linalg.norm(W)
print(f"INT4 directly            : relative error {rel(q4(W)):.4f}   bits/weight 4.00")
for r in (4, 16, 32):
    L = svd_r(W, r)
    print(f"rank-{r:2d} BF16 + INT4 resid: relative error {rel(L + q4(W - L)):.4f}   bits/weight {4 + 16 * r * (m + n) / (m * n):.2f}")
```

```text
INT4 directly            : relative error 0.1395   bits/weight 4.00
rank- 4 BF16 + INT4 resid: relative error 0.0189   bits/weight 4.12
rank-16 BF16 + INT4 resid: relative error 0.0186   bits/weight 4.50
rank-32 BF16 + INT4 resid: relative error 0.0180   bits/weight 5.00
```

{% include recipe.html id="diffusion" %}

<details class="walk" id="walk-lrquant" data-walk="prune/lrquant"><summary>Low rank plus quantization: a float path for the outliers</summary></details>

## Clustering, palettization and Huffman coding

{% include spec.html id="palett" %}

**Weight clustering** replaces each weight with the nearest of $2^b$ shared centroids — a **palette** (look-up table) — found by k-means, and stores a $b$-bit index per weight. Unlike uniform quantization, the palette follows the distribution, so 4–6-bit palettes are near-lossless on most networks. **Deep Compression** (Han, Mao & Dally, 2015) chained three steps — prune 90 % of the weights, cluster the survivors to 5–8-bit palettes (fine-tuning the centroids), then **Huffman-code** the indices and sparse offsets — and reported AlexNet shrinking 35× (240 MB → 6.9 MB) and VGG-16 49× (552 MB → 11.3 MB) without accuracy loss.

Palettization lives on today mainly on **Apple silicon**: Core ML stores palettized weights natively and the Neural Engine and GPU decode them with a lookup, so `coremltools` offers k-means palettization (per tensor or per grouped channel, 1–8 bits) as its headline weight-compression method.

```python
import numpy as np, heapq
rng = np.random.default_rng(3)
w = rng.standard_t(df=4, size=200_000) * 0.02                     # heavy-ish tailed weights

def kmeans_1d(x, k, iters=30):
    c = np.quantile(x, np.linspace(0, 1, k + 2)[1:-1])
    for _ in range(iters):
        a = np.abs(x[:, None] - c[None]).argmin(1)
        c = np.array([x[a == i].mean() if (a == i).any() else c[i] for i in range(k)])
    return c, a

def huffman_bits(counts):                                            # average Huffman code length
    heap = [(c, i) for i, c in enumerate(counts) if c > 0]; heapq.heapify(heap)
    depth = {i: 0 for _, i in heap}; groups = {i: [i] for _, i in heap}; nxt = len(counts)
    while len(heap) > 1:
        c1, i1 = heapq.heappop(heap); c2, i2 = heapq.heappop(heap)
        for j in groups[i1] + groups[i2]: depth[j] += 1
        groups[nxt] = groups.pop(i1) + groups.pop(i2); heapq.heappush(heap, (c1 + c2, nxt)); nxt += 1
    return sum(counts[i] * depth[i] for i in depth) / sum(counts)

sq = lambda y: 10 * np.log10((w ** 2).sum() / ((w - y) ** 2).sum())
for bits in (3, 4, 6):
    c, a = kmeans_1d(w, 2 ** bits)
    qm = 2 ** (bits - 1) - 1                                       # uniform grid with its best (MSE-searched) clip
    uni = max((np.round(w / (c0 / qm)).clip(-qm, qm) * (c0 / qm) for c0 in np.quantile(np.abs(w), np.linspace(0.95, 1, 60))), key=sq)
    hb = huffman_bits(np.bincount(a, minlength=2 ** bits))
    print(f"{bits}-bit: uniform INT (best clip) {sq(uni):5.2f} dB | k-means palette {sq(c[a]):5.2f} dB | palette indices Huffman-coded: {hb:.2f} bits/weight")
```

```text
3-bit: uniform INT (best clip)  9.05 dB | k-means palette 11.03 dB | palette indices Huffman-coded: 2.50 bits/weight
4-bit: uniform INT (best clip) 12.67 dB | k-means palette 15.04 dB | palette indices Huffman-coded: 3.73 bits/weight
6-bit: uniform INT (best clip) 19.20 dB | k-means palette 19.76 dB | palette indices Huffman-coded: 5.93 bits/weight
```

```python
# no-run — Core ML palettization (coremltools 8+), 4-bit k-means palettes per grouped channel
import coremltools as ct
import coremltools.optimize as cto

mlmodel = ct.models.MLModel("model.mlpackage")
op_cfg = cto.coreml.OpPalettizerConfig(nbits=4, mode="kmeans", granularity="per_grouped_channel", group_size=16)
mlmodel = cto.coreml.palettize_weights(mlmodel, cto.coreml.OptimizationConfig(global_config=op_cfg))
mlmodel.save("model-palettized.mlpackage")
```

<details class="walk" id="walk-palett" data-walk="prune/palett"><summary>Palettization: a short list of values and an index for each weight</summary></details>

## Weight sharing more broadly

Palettes share values within a tensor. Other schemes share across a model: **HashedNets** (Chen et al., 2015) map many virtual weights to one real weight by a hash; **cross-layer parameter sharing** (ALBERT, 2019; looped and recurrent-depth transformers, see the companion Language Modelling guide) reuses whole layers; **tied embeddings** share the input embedding and output projection. These change the model rather than compress a trained one, and they shine when *storage* or *download size* is the budget rather than compute.

<div class="callout ponder"><span class="ct">Open question</span>
<p>Low-rank branches absorb outliers; rotations spread them; block scales contain them. All three now work for 4-bit. Which one wins depends on the hardware: a fused low-rank branch costs extra memory traffic, a rotation costs an online transform, a block scale costs metadata bits. Is there a single framework that chooses among them per layer, given the kernel costs?</p>
</div>

## Crossing over: factors and codebooks

**CNN → LLM.** Two current LLM ideas were tried on CNNs first.

- *Product quantization.* “And the Bit Goes Down” (Stock et al., 2020) split ResNet-50’s filters into short sub-vectors, learned a codebook per layer, and chose codewords by the error of the layer’s **output** on real inputs instead of the error of the weights. The authors reported 76.1 % top-1 in 5 MB, a 20-fold reduction. AQLM and QuIP# ([Chapter 7](07_llm_weight_only.md)) use the same objective, with several additive codebooks or a lattice.
- *Activation-aware factorisation.* Zhang et al. (2015) decomposed VGG layers to minimise the error of the responses. ASVD and SVD-LLM do this for transformer matrices.

**LLM → CNN.** Three ideas travel well in the other direction.

- *Low rank plus quantization.* SVDQuant puts the outlier energy into a small 16-bit low-rank branch and quantizes the rest to 4 bits. It was built for diffusion transformers, and it can be applied to the pointwise layers of a CNN, which hold most of its weights. The extra branch costs latency on an NPU, so compare it with simply keeping a few layers at 8 bits.
- *LoRA.* A convolution factorises into a k×k layer with $r$ outputs followed by a 1×1 layer. That gives CNN adapters for a few megabytes per task or per camera site; PEFT supports `Conv2d` directly.
- *Shared codebooks at load time.* Palettized CNNs on Apple hardware use grouped-channel lookup tables, just as LLM exports do. The difference is granularity: with few weights per filter, use one table per 8 to 16 channels, or the tables themselves become the overhead.

## Key Takeaways

- Truncated SVD is optimal for weight error; whitening by the activation covariance (SVD-LLM) makes it optimal for output error.
- Factorisation saves only when k &lt; mn/(m+n); LLM weights decay slowly, so it is most useful combined with other techniques.
- Tucker-2 and CP turn one large convolution into a chain of small ones — the ancestor of depthwise-separable designs.
- A small 16-bit low-rank branch absorbs the outliers that make 4-bit quantization fail (LQER, SVDQuant); fuse it into the kernel.
- k-means palettes beat uniform grids at the same bits; Huffman coding the indices removes their remaining redundancy; Core ML runs palettized weights natively.

## Check Yourself

<details class="check"><summary>For a 4096 × 11 008 MLP weight, up to which rank does a factorisation save parameters?</summary>
<p>k &lt; mn/(m+n) = 4096·11008/15104 ≈ 2985. A rank-512 factorisation stores 512·15104 ≈ 7.7 M parameters vs 45.1 M dense (17 %).</p></details>
<details class="check"><summary>Why does whitening by the Cholesky factor of $XX^\top$ make SVD truncation output-optimal?</summary>
<p>$\Vert(W-\hat W)X\Vert_F^2 = \operatorname{tr}\big((W-\hat W)XX^\top(W-\hat W)^\top\big) = \Vert(W-\hat W)S\Vert_F^2$ with $XX^\top = SS^\top$. Minimising over rank-$k$ $\hat W$ is then Eckart–Young on $WS$, solved by truncating its SVD.</p></details>
<details class="check"><summary>In SVDQuant, why smooth first and then take the low-rank branch from the weights?</summary>
<p>W4A4 needs both operands well behaved. Smoothing moves activation outliers into the weights (activations become easy); the weights then carry concentrated outliers, which live in a few singular directions — exactly what the 16-bit low-rank branch removes, leaving an outlier-free residual for 4-bit quantization.</p></details>
<details class="check"><summary>Why can Huffman coding the palette indices save bits even with a well-trained k-means palette?</summary>
<p>k-means minimises squared error, not entropy: centroids in dense regions are used much more often than those in the tails, so the index distribution is non-uniform and its entropy is below b bits. Huffman coding approaches that entropy.</p></details>
<details class="check"><summary>When is palettization a compute optimization rather than only a storage one?</summary>
<p>When the hardware decodes the palette natively in the datapath (e.g. Apple Neural Engine / GPU lookups, LUT-based FPGA or CPU kernels), so the weights are read in compressed form and expanded close to the multipliers — saving memory bandwidth in memory-bound inference.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Exploiting Linear Structure Within Convolutional Networks | Denton et al., NeurIPS 2014 | [arXiv:1404.0736](https://arxiv.org/abs/1404.0736) | Low-rank conv approximation |
| ASVD | Yuan et al., 2023 | [arXiv:2312.05821](https://arxiv.org/abs/2312.05821) | Activation-aware SVD |
| SVD-LLM | Wang et al., ICLR 2025 | [arXiv:2403.07378](https://arxiv.org/abs/2403.07378) | Truncation-aware whitening |
| Speeding-up CNNs Using Fine-tuned CP-Decomposition | Lebedev et al., ICLR 2015 | [arXiv:1412.6553](https://arxiv.org/abs/1412.6553) | CP decomposition of kernels |
| Compression of Deep CNNs for Fast and Low Power Mobile Applications | Kim et al., ICLR 2016 | [arXiv:1511.06530](https://arxiv.org/abs/1511.06530) | Tucker-2 decomposition |
| LQER | Zhang et al., ICML 2024 | [arXiv:2402.02446](https://arxiv.org/abs/2402.02446) | Low-rank quantization error reconstruction |
| SVDQuant | Li et al., ICLR 2025 | [arXiv:2411.05007](https://arxiv.org/abs/2411.05007) | Low-rank outlier absorption for W4A4 diffusion |
| Deep Compression | Han, Mao & Dally, ICLR 2016 | [arXiv:1510.00149](https://arxiv.org/abs/1510.00149) | Prune + cluster + Huffman |
| Compressing Neural Networks with the Hashing Trick | Chen et al., ICML 2015 | [arXiv:1504.04788](https://arxiv.org/abs/1504.04788) | HashedNets |
| coremltools: Palettization | Apple | [docs](https://apple.github.io/coremltools/docs-guides/source/opt-palettization-overview.html) | Palettized weights on Apple silicon |
| And the Bit Goes Down | Stock et al., ICLR 2020 | [arXiv:1907.05686](https://arxiv.org/abs/1907.05686) | Output-aware product quantization of ResNet-50 |

---

**Next:** [Chapter 16 — Reparameterization, Compact Blocks & NAS](16_compact_architectures.md) — instead of compressing a model after training, design one that is cheap from the start.

[← Back to Contents](./README.md)
