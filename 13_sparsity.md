---
title: "Sparsity Patterns"
description: "When zeros become speed: unstructured vs structured sparsity, storage formats and their break-even points, N:M semi-structured sparsity and sparse tensor cores, block sparsity, activation sparsity (ReLUfication, TEAL), contextual sparsity (Deja Vu, PowerInfer) and why batching erodes it."
techniques: [nm, blocksp, actsp, dynsp, pattern, rigl]
related:
  - { id: langmod-moe, why: "Mixture of experts — conditional sparsity designed into the architecture." }
  - { id: langmod-gpu, why: "Tensor cores, memory bandwidth and why skipping work is hard on GPUs." }
---

[← Back to Contents](./README.md)

# Sparsity Patterns

> **The one-sentence version:** A zero only saves time if the hardware can skip it cheaply, so the pattern of the zeros — scattered, two-in-every-four, whole tiles, whole channels, input-dependent — decides whether sparsity is a speed-up, a storage saving, or nothing at all.

Pruning (Chapter 14) decides *which* weights to remove. This chapter is about the *shape* of what is removed and what each shape buys on real hardware. The distinction matters because the most accurate pruning — removing individual weights anywhere — is the least useful to a GPU, while the most hardware-friendly pruning — removing whole channels — costs the most accuracy.

## Sparsity is not speed

Every sparse format stores the non-zeros **plus metadata** that says where they are, and every sparse kernel spends work decoding that metadata and handling irregular access. Three regimes:

- **Compute-bound dense hardware** (tensor cores at large batch): unstructured sparsity almost never helps below ~90 %, because a dense tensor-core GEMM is so efficient that skipping scattered zeros costs more than multiplying them.
- **Memory-bound kernels** (LLM decode at batch 1): what matters is bytes read. A compressed sparse weight that is decompressed in registers and fed to dense tensor cores (Flash-LLM’s “load-as-sparse, compute-as-dense”) can win at 60–90 % sparsity.
- **CPUs and custom hardware** can exploit unstructured sparsity much earlier — CPUs have no matrix unit to outpace, and dedicated accelerators can be built to skip zeros.

```python
# Bits of storage per ORIGINAL weight for FP16 values at different sparsities and formats.
import numpy as np
rows = cols = 4096; n = rows * cols
print("sparsity | dense | bitmask+values | CSR (16b col idx) | 2:4 (2b idx) | block 32x32 (CSR of blocks)")
for s in (0.5, 0.7, 0.9, 0.95):
    nnz = n * (1 - s)
    dense = 16
    bitmask = (n + nnz * 16) / n
    csr = (nnz * (16 + 16) + (rows + 1) * 32) / n
    nm = f"{16 * 0.5 + 0.5 * 2:12.2f}" if abs(s - 0.5) < 1e-9 else f"{'n/a':>12s}"    # 2:4 is exactly 50 %
    blocks = (n / 1024) * (1 - s); block = (blocks * 1024 * 16 + blocks * 16 + (rows // 32 + 1) * 32) / n
    print(f"  {s:4.0%}   | {dense:5.1f} | {bitmask:14.2f} | {csr:17.2f} | {nm} | {block:10.2f}")
```

```text
sparsity | dense | bitmask+values | CSR (16b col idx) | 2:4 (2b idx) | block 32x32 (CSR of blocks)
   50%   |  16.0 |           9.00 |             16.01 |         9.00 |       8.01
   70%   |  16.0 |           5.80 |              9.61 |          n/a |       4.80
   90%   |  16.0 |           2.60 |              3.21 |          n/a |       1.60
   95%   |  16.0 |           1.80 |              1.61 |          n/a |       0.80
```

CSR with 16-bit column indices *doubles* the cost of each surviving weight, so at 50 % sparsity it saves nothing; bitmasks and 2:4 metadata are much cheaper; block formats amortise their index over a whole tile. With low-bit values the overhead is proportionally worse — an INT4 weight with a 16-bit index is mostly index.

## Structured vs unstructured

<div class="lab" data-lab="nm" id="lab-nm"><noscript>Interactive lab: the same 16×16 weight matrix masked by unstructured magnitude pruning, 2:4, 4:8, 1:4, 4×4 blocks and whole rows, with the weight energy kept, index bits per kept weight, and which hardware can exploit each.</noscript></div>

| Pattern | Granularity | Accuracy at 50 % | Speed-up on | Metadata |
|---|---|---|---|---|
| Unstructured | single weights | best | CPUs, sparse accelerators, memory-bound decode at high sparsity | bitmask or indices |
| N:M (2:4) | N kept of every M along the reduction dim | close to unstructured | NVIDIA Ampere → Blackwell sparse tensor cores (2× math), some NPUs | 2 bits per kept weight |
| Block (e.g. 32×32) | tiles | lower | block-sparse GPU/NPU kernels at 70–90 % | one index per block |
| Channel / head / layer | whole rows, heads, layers | lowest (needs retraining) | everything — it is a smaller dense model | none |
| Activation / contextual | input-dependent | depends on calibration | batch-1 decode, CPU offload | computed at run time |

## N:M semi-structured sparsity

{% include spec.html id="nm" %}

NVIDIA’s Ampere architecture introduced **2:4 structured sparsity**: in every group of four consecutive weights along the reduction dimension, at most two are non-zero. The compressed matrix stores the two values plus a 2-bit index for each, and **sparse tensor cores** use the indices to select the matching activations, doing half the multiplications — up to 2× the dense math rate for FP16, BF16, INT8, FP8, and on Blackwell FP4. The constraint is local enough that 2:4 masks lose little accuracy compared with unstructured 50 %, and global enough for hardware.

```python
import numpy as np
rng = np.random.default_rng(0)
W = rng.standard_normal((512, 1024)).astype(np.float32)

def mask_nm(W, n=2, m=4):                            # keep the n largest |w| in each group of m along the input dim
    g = np.abs(W).reshape(W.shape[0], -1, m)
    keep = np.argsort(-g, axis=-1)[..., :n]
    mask = np.zeros_like(g, dtype=bool); np.put_along_axis(mask, keep, True, axis=-1)
    return mask.reshape(W.shape)

def compress_24(W, mask):                             # values (half the columns) + 2-bit positions
    vals = W[mask].reshape(W.shape[0], -1)
    pos = np.nonzero(mask.reshape(W.shape[0], -1, 4))[2].reshape(W.shape[0], -1).astype(np.uint8)
    return vals, pos
def decompress_24(vals, pos, shape):
    out = np.zeros((shape[0], shape[1] // 4, 4), np.float32)
    g = np.repeat(np.arange(shape[1] // 4)[None, :], shape[0], 0).repeat(2, 1)
    np.put_along_axis(out.reshape(shape[0], -1), (g * 4 + pos.reshape(shape[0], -1)).astype(int), vals, axis=1)
    return out.reshape(shape)

m24 = mask_nm(W); vals, pos = compress_24(W, m24)
print("2:4 round-trip exact:", np.array_equal(decompress_24(vals, pos, W.shape), W * m24))
print(f"storage: dense FP16 {W.size * 2 / 1e6:.2f} MB -> 2:4 FP16 values + 2-bit indices {(vals.size * 2 + pos.size / 4) / 1e6:.2f} MB")
energy = lambda m: (W[m] ** 2).sum() / (W ** 2).sum()
thr = np.quantile(np.abs(W), 0.5)
print(f"weight energy kept at 50 %: unstructured {energy(np.abs(W) > thr):.3f} | 2:4 {energy(m24):.3f} | 4:8 {energy(mask_nm(W, 4, 8)):.3f}")
```

```text
2:4 round-trip exact: True
storage: dense FP16 1.05 MB -> 2:4 FP16 values + 2-bit indices 0.59 MB
weight energy kept at 50 %: unstructured 0.928 | 2:4 0.868 | 4:8 0.897
```

The NVIDIA recipe (**ASP**, Mishra et al., 2021) is simple: train dense, prune to 2:4 by magnitude, then retrain with the original schedule; reported results match dense accuracy across vision, detection, translation and language models. For LLMs, one-shot SparseGPT or Wanda in 2:4 mode (Chapter 14) with a short distillation recovers most of the loss. In practice end-to-end speed-ups are smaller than 2× — typically 1.1–1.5× — because only the GEMMs speed up and only when they are compute-bound; for memory-bound decode, the 2:4 compression (≈ 56 % of dense FP16 bytes) is the main saving.

```python
# no-run — PyTorch semi-structured sparsity (cuSPARSELt / CUTLASS backends, Ampere+ GPU)
import torch
from torch.sparse import to_sparse_semi_structured
linear = torch.nn.Linear(4096, 4096).half().cuda()
mask = ...                                                     # a 2:4 mask from SparseGPT / Wanda / magnitude
linear.weight = torch.nn.Parameter(to_sparse_semi_structured(linear.weight.masked_fill(~mask, 0)))
y = linear(torch.randn(2048, 4096, dtype=torch.half, device="cuda"))   # runs on sparse tensor cores
```

<figure class="algo" data-intro="The ASP workflow for 2:4 sparsity (vision and NLP models). For LLMs replace steps 2–3 with one-shot SparseGPT/Wanda plus distillation.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">2:4 sparsity, the ASP recipe</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>dense trained model, the original training recipe</div>
<ol class="algo-lines">
<li data-note="Start from a fully trained dense model — sparsity from scratch is harder to optimise.">train dense to convergence</li>
<li data-note="For every eligible GEMM weight, keep the 2 largest |w| of each group of 4 along the input dimension. Permuting input channels first (channel permutation) can keep more magnitude.">mask ← top-2-of-4 |W| (optionally after channel permutation)</li>
<li data-note="Retrain with the mask fixed (masked gradients), same schedule and hyper-parameters.">retrain with W ⊙ mask for the original schedule</li>
<li data-note="Compress to values + 2-bit metadata; cuSPARSELt / TensorRT select sparse tensor-core kernels.">compress; deploy on sparse tensor cores</li>
<li data-note="Quantize after sparsifying (FP8/INT8, or FP4 on Blackwell) — sparse tensor cores support them.">optionally quantize (stage 6) on top</li>
</ol>
<div class="algo-sig"><b>out</b>a 2:4 model at dense accuracy with up to 2× GEMM throughput</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

<details class="walk" id="walk-nm" data-walk="prune/nm"><summary>2:4 sparsity: two of every four weights</summary></details>

## Block sparsity

{% include spec.html id="blocksp" %}

Zero whole tiles — 16×16, 32×32 or the hardware’s MMA tile — and a kernel can skip a tile with one index check and run dense tensor-core math on the rest. Block sparsity costs more accuracy than unstructured at the same density (it removes groups that contain some important weights), so it needs training-time pruning (block movement pruning, Lagunas et al., 2021) and pays off at high sparsity, 70–90 %. It is also how *attention* sparsity is implemented (block-sparse attention masks, Chapter 17’s companion techniques).

<details class="walk" id="walk-blocksp" data-walk="prune/blocksp"><summary>Block sparsity: zeros in tiles that match the vector unit</summary></details>

## Kernel patterns for CNNs

{% include spec.html id="pattern" %}

A 3×3 kernel has nine weights, too few for a block and awkward for 2:4. **PatDNN** (Niu et al., 2020) lets every kernel keep exactly four weights, but only in one of a small set of shapes, and removes some kernels completely (*connectivity pruning*). The compiler then groups kernels with the same shape and generates straight-line SIMD code for each group. There are no per-weight indices and no branches.

```python
import numpy as np
from itertools import combinations
rng = np.random.default_rng(0)
K = rng.standard_normal((4096, 9)) * np.array([.7, 1, .7, 1, 1.5, 1, .7, 1, .7])    # trained 3x3 kernels are strongest in the centre
E = K ** 2; tot = E.sum()
shapes = np.array([[i in c or i == 4 for i in range(9)] for c in combinations([0, 1, 2, 3, 5, 6, 7, 8], 3)])   # centre + any 3 others: 56 shapes
count = np.bincount((E @ shapes.T).argmax(1), minlength=len(shapes)); top = shapes[np.argsort(-count)[:8]]        # keep the 8 most popular
print(f"energy kept with 4 of 9 weights: any 4 {np.sort(E, 1)[:, -4:].sum() / tot:.3f} | 56 shapes {(E @ shapes.T).max(1).sum() / tot:.3f} | 8 shapes {(E @ top.T).max(1).sum() / tot:.3f}")
print(f"index bits per kernel: any 4 -> {np.log2(126):.1f}, 8 shapes -> 3")
```

```text
energy kept with 4 of 9 weights: any 4 0.887 | 56 shapes 0.870 | 8 shapes 0.798
index bits per kernel: any 4 -> 7.0, 8 shapes -> 3
```

Eight shapes keep about 90 % of what free choice would (0.798 of 0.887), and retraining recovers the rest. The catch is the compiler: without pattern-aware code generation these are ordinary zeros and nothing gets faster.

<details class="walk" id="walk-pattern" data-walk="prune/pattern"><summary>Pattern pruning: every 3 × 3 kernel keeps four weights</summary></details>

## Activation sparsity

{% include spec.html id="actsp" %}

Weights are not the only zeros. After a ReLU, typically more than half of the MLP’s hidden activations are exactly zero — and every zero activation means a whole **column of the down-projection weight** need not be read. Modern LLMs use SiLU/GELU, which are rarely exactly zero, so two approaches recover the sparsity:

- **ReLUfication** (Mirzadeh et al., 2023): swap the activation back to ReLU (or add ReLUs) and fine-tune briefly; reported ~90 % sparsity in the MLP with little accuracy loss and large decode savings.
- **Thresholding** (TEAL, Liu et al., 2024; CATS, 2024): training-free — zero hidden-state entries whose magnitude is below a per-tensor threshold calibrated for a target sparsity. TEAL reported 40–50 % model-wide sparsity with small degradation and up to ~1.5–1.8× decode speed with custom kernels.

```python
import numpy as np
rng = np.random.default_rng(1)
d, h, T = 1024, 4096, 2048
x = rng.standard_t(df=5, size=(T, h))                         # heavy-tailed hidden states (pre down-proj)
W_down = rng.standard_normal((h, d)) / np.sqrt(h)
Y = x @ W_down
print("sparsity | threshold | relative output error | down-proj bytes read at batch 1")
for s in (0.25, 0.4, 0.5, 0.6, 0.75):
    t = np.quantile(np.abs(x), s)                            # per-tensor threshold calibrated for sparsity s
    xs = np.where(np.abs(x) > t, x, 0)
    err = np.linalg.norm(Y - xs @ W_down) / np.linalg.norm(Y)
    print(f"  {s:4.0%}   |   {t:5.3f}   |       {err:6.3f}          |  {1 - s:4.0%} of the weight columns")
```

```text
sparsity | threshold | relative output error | down-proj bytes read at batch 1
   25%   |   0.337   |        0.075          |   75% of the weight columns
   40%   |   0.560   |        0.155          |   60% of the weight columns
   50%   |   0.727   |        0.221          |   50% of the weight columns
   60%   |   0.920   |        0.299          |   40% of the weight columns
   75%   |   1.300   |        0.446          |   25% of the weight columns
```

Magnitude thresholding is cheap because small activations contribute little: removing the smallest quarter of entries costs a few percent of output error. (This is one random layer; real hidden states concentrate more energy in fewer entries, which is why TEAL reaches 40–50 % sparsity model-wide with small degradation.) The saving is real only at **batch 1 or small batches**: each token zeroes a different set of entries, and the kernel must read the union of the needed columns.

<details class="walk" id="walk-actsp" data-walk="prune/actsp"><summary>Activation sparsity: skip the inputs that are zero</summary></details>

## Contextual (dynamic) sparsity

{% include spec.html id="dynsp" %}

**Deja Vu** (Liu et al., 2023) takes the idea further: a small learned **predictor** looks at each layer’s input and guesses which attention heads and MLP neurons will matter *for this token*, so only those are computed — reporting about 2× decode speed-up on OPT-175B. **PowerInfer** (Song et al., 2023) exploits the skew of neuron activation frequency: “hot” neurons that fire for most tokens stay on the GPU, “cold” ones live on the CPU and are computed there only when predicted active — a hybrid that runs large models on a single consumer GPU.

Both run into the same wall: **batching**. Contextual sparsity is per token, and a batch must compute the union of every token’s active set.

```python
import numpy as np
rng = np.random.default_rng(2)
h, tokens = 4096, 4096
# per-neuron firing probabilities are skewed: a few "hot" neurons, many rarely-active ones
p_fire = np.clip(rng.lognormal(mean=-2.6, sigma=1.0, size=h), 0, 1)
active = rng.random((tokens, h)) < p_fire                      # which neurons each token needs
print(f"average neurons active per token: {active.mean():.1%}")
for B in (1, 4, 16, 64, 256):
    union = np.mean([active[i:i + B].any(0).mean() for i in range(0, tokens, B)])
    print(f"batch {B:3d}: neurons that must be computed = {union:5.1%}  ->  max saving {1 - union:5.1%}")
```

```text
average neurons active per token: 11.9%
batch   1: neurons that must be computed = 11.9%  ->  max saving 88.1%
batch   4: neurons that must be computed = 33.1%  ->  max saving 66.9%
batch  16: neurons that must be computed = 66.9%  ->  max saving 33.1%
batch  64: neurons that must be computed = 92.2%  ->  max saving  7.8%
batch 256: neurons that must be computed = 99.5%  ->  max saving  0.5%
```

That is why contextual sparsity targets local, latency-bound inference, and why **mixture-of-experts** — sparsity designed into the architecture with routing trained end to end, and expert parallelism that keeps batching efficient — is the form of conditional computation that dominates at datacenter scale (see the companion Language Modelling guide).

<div class="callout hw"><span class="ct">Hardware</span>
<p>NVIDIA sparse tensor cores (A100, H100, B200/B300) support 2:4 for FP16/BF16/TF32, INT8, FP8 and (Blackwell) FP4. Quoted “sparse” TFLOP/s figures assume 2:4 — always compare dense to dense. Some mobile NPUs support weight sparsity with their own block or N:M constraints; CPUs exploit unstructured sparsity in software (oneDNN, DeepSparse-style runtimes).</p>
</div>

<div class="callout ponder"><span class="ct">Open question</span>
<p>Weight sparsity, activation sparsity, MoE routing and low-bit quantization all remove “unneeded” information, and they compose poorly in practice — each assumes the others are absent. Is there a unified description (bits per useful MAC?) under which the best combination for a given chip can be optimised directly?</p>
</div>

<details class="walk" id="walk-dynsp" data-walk="prune/dynsp"><summary>Contextual sparsity: predict which neurons this token needs</summary></details>

## Training sparse from the start

{% include spec.html id="rigl" %}

Pruning needs a dense network first. **RigL** (Evci et al., 2020) never trains one. It starts from a random sparse mask, and every few hundred steps it *drops* the active weights with the smallest magnitude and *grows* the same number of inactive ones where the loss gradient is largest. Memory and compute stay at the sparse level, apart from the occasional dense gradient. The authors report matching or beating dense-to-sparse pruning on ResNet-50 when training runs longer. It is most useful where sparse kernels exist, on CPUs, FPGAs and sparse accelerators.

<details class="walk" id="walk-rigl" data-walk="prune/rigl"><summary>RigL: sparse from the first step, with changing connections</summary></details>

## Crossing over: sparsity between CNNs and LLMs

| Idea | From | On the other side |
|---|---|---|
| 2:4 with one-shot masks | LLMs (SparseGPT, Wanda) | Works on CNN convolutions after flattening each kernel. The four weights of a group should run along the *input channels*, which is the layout tensor cores expect. TensorRT accelerates 2:4 convolutions as well as matrix products |
| Kernel patterns | CNNs | 2:4 *is* a pattern set: 6 shapes of 4 positions. The lesson “limit the shapes, then compile for them” came from both sides |
| ReLU activation sparsity | CNNs | LLM feed-forward layers lost it with GELU and SwiGLU. Work on ReLU-fied LLMs brings it back, and Deja Vu predicts it |
| Contextual sparsity | LLMs | The CNN relative is spatial: skip background regions, or reuse unchanged areas between video frames |
| Zero-aware accelerators (EIE, SCNN) | CNNs | Sparse units in recent LLM and FPGA designs reuse the same compressed formats |

## Key Takeaways

- A zero is only speed if the hardware skips it; pattern matters more than count.
- Unstructured sparsity is most accurate and least useful to GPUs, except for compressed loading in memory-bound decode.
- 2:4 sparsity runs on sparse tensor cores at up to 2× GEMM throughput, with accuracy close to unstructured 50 % after a retrain or a one-shot prune plus recovery.
- Block sparsity amortises indices over tiles and pays at 70–90 %; channel pruning is just a smaller dense model.
- Activation and contextual sparsity save bytes at batch 1, but batching computes the union of active sets — MoE is the batch-friendly form of conditional computation.
- Kernel patterns give CNNs near-free choice of weights with regular code, but only with a compiler that knows the patterns.
- RigL trains sparse from the first step by dropping small weights and growing where gradients are large.

## Check Yourself

<details class="check"><summary>At 50 % sparsity with FP16 values, why does CSR with 16-bit column indices save no memory?</summary>
<p>Each surviving weight costs 16 bits of value plus 16 bits of index = 32 bits, and half the weights survive, so the average is 16 bits per original weight — the same as dense, plus row pointers.</p></details>
<details class="check"><summary>What does the 2-bit metadata of a 2:4 matrix encode, and how big is a 4096 × 4096 FP16 2:4 weight?</summary>
<p>For each kept value, its position (0–3) within its group of four. Values: 4096 × 2048 × 2 B = 16 MiB; indices: 4096 × 2048 × 2 bits = 2 MiB; total 18 MiB vs 32 MiB dense (56 %).</p></details>
<details class="check"><summary>Why is end-to-end speed-up from 2:4 sparsity usually well below 2×?</summary>
<p>Only the GEMMs on sparse weights get faster, and only when they are compute-bound; attention, normalisation, communication and memory-bound phases are unchanged, and the sparse kernels carry metadata overhead.</p></details>
<details class="check"><summary>Activation thresholding zeroes 50 % of entries per token. Why might a batch of 64 tokens save almost nothing?</summary>
<p>Each token zeroes a different set of entries; the kernel must read every weight column needed by any token in the batch. The union of active sets grows quickly with batch size, so the shared saving shrinks toward zero.</p></details>
<details class="check"><summary>Why does block sparsity need training-time pruning more than 2:4 does?</summary>
<p>Removing whole tiles discards groups that contain important weights along with unimportant ones; the network must re-learn to route around the missing blocks. 2:4’s local constraint keeps the two largest weights of every four, which loses much less without retraining.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Accelerating Sparse Deep Neural Networks | Mishra et al. (NVIDIA), 2021 | [arXiv:2104.08378](https://arxiv.org/abs/2104.08378) | 2:4 sparsity, ASP recipe |
| Learning N:M Fine-grained Structured Sparse Neural Networks From Scratch | Zhou et al., ICLR 2021 | [arXiv:2102.04010](https://arxiv.org/abs/2102.04010) | N:M training |
| Flash-LLM | Xia et al., VLDB 2024 | [arXiv:2309.10285](https://arxiv.org/abs/2309.10285) | Load-as-sparse, compute-as-dense |
| Block Pruning For Faster Transformers | Lagunas et al., EMNLP 2021 | [arXiv:2109.04838](https://arxiv.org/abs/2109.04838) | Block movement pruning |
| GPU Kernels for Block-Sparse Weights | Gray, Radford & Kingma (OpenAI), 2017 | [openai.com](https://openai.com/research/block-sparse-gpu-kernels) | Block-sparse kernels |
| ReLU Strikes Back | Mirzadeh et al., ICLR 2024 | [arXiv:2310.04564](https://arxiv.org/abs/2310.04564) | ReLUfication |
| TEAL: Training-Free Activation Sparsity in LLMs | Liu et al., 2024 | [arXiv:2408.14690](https://arxiv.org/abs/2408.14690) | Magnitude thresholding |
| CATS: Contextually-Aware Thresholding for Sparsity | Lee et al., 2024 | [arXiv:2404.08763](https://arxiv.org/abs/2404.08763) | Threshold-based activation sparsity |
| Deja Vu | Liu et al., ICML 2023 | [arXiv:2310.17157](https://arxiv.org/abs/2310.17157) | Contextual sparsity predictors |
| PowerInfer | Song et al., SOSP 2024 | [arXiv:2312.12456](https://arxiv.org/abs/2312.12456) | Hot/cold neuron GPU–CPU split |
| torch.sparse semi-structured | PyTorch | [docs](https://docs.pytorch.org/docs/stable/sparse.html) | 2:4 API |
| PatDNN | Niu et al., ASPLOS 2020 | [arXiv:2001.00138](https://arxiv.org/abs/2001.00138) | Pattern and connectivity pruning with a compiler |
| Rigging the Lottery: Making All Tickets Winners (RigL) | Evci et al., ICML 2020 | [arXiv:1911.11134](https://arxiv.org/abs/1911.11134) | Dynamic sparse training |

---

**Next:** [Chapter 14 — Pruning](14_pruning.md) — how to choose what to remove: magnitude, Hessian, movement and activation-aware criteria, one-shot and iterative schedules, and structured pruning of LLMs and MoEs.

[← Back to Contents](./README.md)
