---
title: "LoRA, QLoRA & Variants"
description: "Training a compressed model cheaply: LoRA's low-rank update, QLoRA's NF4 base with double quantization and paged optimizers, DoRA, AdaLoRA, LoRA+, quantization-aware initialisation (LoftQ, PiSSA), and how to merge adapters without breaking the quantized deployment."
techniques: [lora, qlora, dora, adalora, loraplus, loftq]
related:
  - { id: langmod-lora, why: "LoRA and its descendants for LLM fine-tuning in depth." }
  - { id: huggingface, why: "PEFT, bitsandbytes and TRL in the Hugging Face stack." }
---

[← Back to Contents](./README.md)

# LoRA, QLoRA & Variants

> **The one-sentence version:** Fine-tuning updates have low intrinsic rank, so you can freeze the (possibly quantized) weights and train a small product BA instead — cutting trainable parameters by 100–1000× and making a 70 B fine-tune fit on one GPU — as long as you merge it back into the deployable model the right way.

Parameter-efficient fine-tuning is not an inference optimization; a merged LoRA costs exactly what the base model costs. It belongs in this atlas for two reasons. It is the **cheapest recovery step** after compression — a few hundred steps of LoRA on top of a pruned or quantized model recover a surprising share of the loss. And **QLoRA** made fine-tuning itself a compression problem: the frozen base is stored in 4 bits, and getting the result *back* into a production format is where most teams lose accuracy.

## LoRA

{% include spec.html id="lora" %}

LoRA (Hu et al., 2021) freezes a weight $W \in \mathbb{R}^{d\times k}$ and learns an update of rank $r \ll \min(d, k)$:

$$h = Wx + \frac{\alpha}{r}\,BAx,\qquad B \in \mathbb{R}^{d\times r},\ A \in \mathbb{R}^{r\times k},\qquad B_0 = 0.$$

Initialising $B$ to zero makes the adapted model identical to the base at step 0. Only $r(d + k)$ parameters train, so optimizer states and gradients shrink by the same factor; after training, $W^{\prime} = W + \tfrac{\alpha}{r}BA$ is computed once and the adapter disappears.

<figure class="algo" data-fig="lora" data-intro="A LoRA linear layer from initialisation to merge.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">LoRA fine-tuning of one linear layer</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>frozen W (d × k), rank r, scaling α</div>
<ol class="algo-lines">
<li data-s="0" data-note="The base weight never receives a gradient — it can even be stored quantized (QLoRA).">freeze W</li>
<li data-s="1" data-note="A gets a random (Kaiming-uniform) init, B starts at zero, so BA = 0 and training starts exactly at the base model.">A ← Kaiming(r × k) ;  B ← 0 (d × r)</li>
<li data-s="2" data-note="Forward: the adapter path is two thin matmuls — cheap compared with Wx.">h ← W x + (α / r) · B (A x)</li>
<li data-s="2" data-note="Only A and B are updated: r(d + k) parameters instead of dk.">update A, B with AdamW</li>
<li data-s="3" data-note="Merge for inference: one dense matmul, no extra latency. Merge into the high-precision weights, then quantize for deployment.">W′ ← W + (α / r) · B A</li>
</ol>
<div class="algo-sig"><b>out</b>W′ with the same shape and cost as W</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import torch, torch.nn as nn
torch.manual_seed(0)

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32):
        super().__init__()
        self.base, self.scale = base, alpha / r
        for p in self.base.parameters(): p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(self, x): return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T
    def merged(self):
        m = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        m.weight.data = self.base.weight.data + self.scale * self.B.data @ self.A.data
        if self.base.bias is not None: m.bias.data = self.base.bias.data.clone()
        return m

d, k = 1024, 1024
base = nn.Linear(k, d); target = nn.Linear(k, d)
with torch.no_grad():                                         # the "task" needs a rank-8 change to W
    target.weight.copy_(base.weight + 0.05 * torch.randn(d, 8) @ torch.randn(8, k) / 8 ** 0.5)
    target.bias.copy_(base.bias)
lora = LoRALinear(base, r=16)
opt = torch.optim.AdamW([lora.A, lora.B], lr=2e-3)
x = torch.randn(4096, k)
for step in range(400):
    i = torch.randint(0, 4096, (256,)); opt.zero_grad()
    nn.functional.mse_loss(lora(x[i]), target(x[i])).backward(); opt.step()
with torch.no_grad():
    print(f"trainable {lora.A.numel() + lora.B.numel():,} of {base.weight.numel():,} ({100 * (lora.A.numel() + lora.B.numel()) / base.weight.numel():.2f} %)")
    print(f"relative error vs target: before {((base(x) - target(x)).norm() / target(x).norm()).item():.4f}, "
          f"after LoRA {((lora(x) - target(x)).norm() / target(x).norm()).item():.4f}")
    print("merged layer identical to adapter path:", torch.allclose(lora.merged()(x), lora(x), atol=1e-5))
```

```text
trainable 32,768 of 1,048,576 (3.12 %)
relative error vs target: before 0.9390, after LoRA 0.0082
merged layer identical to adapter path: True
```

Practical defaults (as of 2026): adapters on **all linear layers** (attention and MLP), rank 16–64, $\alpha = 2r$ or rsLoRA’s $\alpha/\sqrt{r}$ scaling for higher ranks, learning rate ~1–2 × 10⁻⁴ (10× the full fine-tuning rate). LoRA underperforms full fine-tuning on tasks that need a lot of new knowledge (continued pre-training, large domain shifts) and matches it on most instruction and preference tuning.

<details class="walk" id="walk-lora" data-walk="kd/lora"><summary>LoRA: train a thin correction beside a frozen weight</summary></details>

## QLoRA

{% include spec.html id="qlora" %}

QLoRA (Dettmers et al., 2023) stores the frozen base in **4-bit NF4** (Chapter 2) and trains LoRA adapters in BF16 on top, dequantizing the base weights on the fly in each forward and backward pass. Three details make it work:

1. **NF4** — levels at Gaussian quantiles, block size 64, matched to normally distributed weights.
2. **Double quantization** — the per-block FP32 absmax scales (0.5 bits per weight at block 64) are themselves quantized to 8 bits in blocks of 256, cutting their cost to ≈ 0.127 bits per weight.
3. **Paged optimizers** — optimizer states live in CUDA unified memory and page to CPU RAM during the memory spikes of long sequences, instead of crashing.

```python
def bits_per_weight_nf4(block=64, double_quant=True, dq_block=256):
    scale_bits = (8 / block + 32 / (block * dq_block)) if double_quant else 32 / block
    return 4 + scale_bits

for dq in (False, True):
    print(f"NF4, block 64, double quant={dq!s:5s}: {bits_per_weight_nf4(double_quant=dq):.4f} bits/weight")

def finetune_memory_gb(params_b, mode, r_frac=0.004):
    P = params_b * 1e9
    if mode == "full (BF16 + AdamW)": return P * (2 + 2 + 4 + 4 + 4) / 1e9          # weights, grads, master, m, v
    lora = P * r_frac                                                                   # ~0.4 % trainable at r=16 on all linears
    base = P * (2 if mode == "LoRA (BF16 base)" else bits_per_weight_nf4() / 8)
    return (base + lora * (2 + 2 + 4 + 4 + 4)) / 1e9
for size in (8, 70):
    print(f"{size:3d} B: " + " | ".join(f"{m} {finetune_memory_gb(size, m):6.1f} GB" for m in ("full (BF16 + AdamW)", "LoRA (BF16 base)", "QLoRA (NF4 base)")))
```

```text
NF4, block 64, double quant=False: 4.5000 bits/weight
NF4, block 64, double quant=True : 4.1270 bits/weight
  8 B: full (BF16 + AdamW)  128.0 GB | LoRA (BF16 base)   16.5 GB | QLoRA (NF4 base)    4.6 GB
 70 B: full (BF16 + AdamW) 1120.0 GB | LoRA (BF16 base)  144.5 GB | QLoRA (NF4 base)   40.6 GB
```

Activations and the KV of long sequences come on top (gradient checkpointing keeps them manageable), but the arithmetic shows why QLoRA changed who can fine-tune: a 70 B model goes from a multi-node job to a single 48–80 GB GPU.

<div class="callout pitfall"><span class="ct">Pitfall — merging into a quantized base</span>
<p>The adapter was trained against <em>dequantized NF4</em> weights. Merging it into the NF4 weights re-quantizes W + BA, which rounds most of BA away; merging into the original BF16 weights gives a model the adapter was not trained against (it compensated for NF4 error that is no longer there). The robust path: merge into BF16, then quantize the merged model for deployment with a calibrated method (GPTQ/AWQ/FP8/NVFP4) on your fine-tuning domain — and evaluate after quantization. QA-LoRA (2023) constrains the adapter group-wise so that the merge stays exactly INT4.</p>
</div>

{% include recipe.html id="finetune-one-gpu" %}

<div class="lab" data-lab="ftmem" id="lab-ftmem"><noscript>Interactive lab: Memory for full fine-tuning, LoRA and QLoRA at any size and rank, against the memory you have.</noscript></div>

<details class="walk" id="walk-qlora" data-walk="kd/qlora"><summary>QLoRA: a 4-bit base with a float adapter</summary></details>

## DoRA

{% include spec.html id="dora" %}

DoRA (Liu et al., 2024) observes that full fine-tuning changes a weight’s **magnitude** and **direction** in a pattern LoRA cannot mimic (LoRA changes both together, proportionally). It decomposes each column: $W = m\,\frac{V}{\Vert V\Vert_c}$ with magnitude vector $m$ trained directly and direction $V = W_0 + BA$ updated by LoRA. At the same rank, DoRA consistently beats LoRA and narrows the gap to full fine-tuning; the cost is a column-norm computation per step (and it merges like LoRA).

```python
import torch
torch.manual_seed(1)
d, k, r = 512, 512, 8
W0 = torch.randn(d, k) / k ** 0.5
m = W0.norm(dim=0, keepdim=True).clone().requires_grad_(True)     # column magnitudes, trained directly
A = (torch.randn(r, k) / k ** 0.5).requires_grad_(True); B = torch.zeros(d, r, requires_grad=True)

def dora_weight():
    V = W0 + B @ A                                                  # direction updated by LoRA
    return m * V / V.norm(dim=0, keepdim=True)
print("identical to W0 at init:", torch.allclose(dora_weight(), W0, atol=1e-6))
print("trainable:", m.numel() + A.numel() + B.numel(), "vs LoRA", A.numel() + B.numel(), "vs full", W0.numel())
```

```text
identical to W0 at init: True
trainable: 8704 vs LoRA 8192 vs full 262144
```

<details class="walk" id="walk-dora" data-walk="kd/dora"><summary>DoRA: train direction and length apart</summary></details>

## AdaLoRA

{% include spec.html id="adalora" %}

A fixed rank everywhere wastes capacity on matrices that need little and starves those that need more. AdaLoRA (Zhang et al., 2023) parameterises each update as an SVD-like triple $P\Lambda Q$ (with orthogonality regularisers on $P$ and $Q$), scores each singular triplet by a smoothed sensitivity of the loss, and prunes low-importance singular values on a schedule — reallocating a **global** rank budget toward the layers (often the MLP and later layers) where it buys the most.

<details class="walk" id="walk-adalora" data-walk="kd/adalora"><summary>AdaLoRA: give rank to the layers that need it</summary></details>

## LoRA+

{% include spec.html id="loraplus" %}

LoRA+ (Hayou et al., 2024) shows from width-scaling arguments that using the same learning rate for $A$ and $B$ is inefficient at large width: $B$ should learn faster. Setting $\eta_B = \lambda\,\eta_A$ with $\lambda \approx 16$ improves performance and speeds convergence (up to ~2× reported) at zero cost — it is two optimizer parameter groups.

```python
import torch, torch.nn as nn
torch.manual_seed(2)
model = nn.ModuleDict({"q_proj": nn.Linear(256, 256), "v_proj": nn.Linear(256, 256)})
adapters = {n: (nn.Parameter(torch.randn(16, 256) * 0.01), nn.Parameter(torch.zeros(256, 16))) for n in model}
lr_A, ratio = 2e-4, 16
opt = torch.optim.AdamW([
    {"params": [a for a, _ in adapters.values()], "lr": lr_A},
    {"params": [b for _, b in adapters.values()], "lr": lr_A * ratio},        # LoRA+: B learns 16x faster
], weight_decay=0.0)
print([f"group {i}: {len(g['params'])} tensors at lr {g['lr']:.1e}" for i, g in enumerate(opt.param_groups)])
```

```text
['group 0: 2 tensors at lr 2.0e-04', 'group 1: 2 tensors at lr 3.2e-03']
```

<details class="walk" id="walk-loraplus" data-walk="kd/loraplus"><summary>LoRA+: a faster learning rate for B</summary></details>

## Quantization-aware initialisation: LoftQ and PiSSA

{% include spec.html id="loftq" %}

QLoRA starts from $Q = \operatorname{quant}(W)$ and $BA = 0$, so at step 0 the model carries the full quantization error, and at 2–3 bits that error is large. **LoftQ** (Li et al., 2023) instead initialises the pair so that $Q + BA \approx W$: alternate between quantizing the residual and taking its best rank-$r$ approximation. **PiSSA** (Meng et al., 2024) initialises $A$ and $B$ from the **principal** singular vectors of $W$ (trained) and freezes — and can quantize — the residual, which has a smaller range and quantizes better.

<figure class="algo" data-intro="LoftQ’s alternating initialisation. A handful of iterations is enough.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">LoftQ initialisation</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>pre-trained W, rank r, quantizer q (e.g. NF2/NF4), iterations T (≈ 5)</div>
<ol class="algo-lines">
<li data-note="Start with no adapter.">B A ← 0</li>
<li data-note="Alternate T times.">for t ← 1 … T:</li>
<li class="i1" data-note="Quantize whatever the adapter does not explain.">Q ← q(W − B A)</li>
<li class="i1" data-note="Best rank-r approximation of the quantization residual (truncated SVD).">U Σ Vᵀ ← SVD(W − Q) ;  B ← U_r Σ_r^½ ;  A ← Σ_r^½ V_rᵀ</li>
<li data-note="Fine-tune A, B as usual on top of the frozen Q.">return Q, A, B</li>
</ol>
<div class="algo-sig"><b>out</b>a quantized base and an adapter that already cancels most of its error</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

```python
import numpy as np
rng = np.random.default_rng(3)
d, r = 1024, 32
U, _ = np.linalg.qr(rng.standard_normal((d, d))); V, _ = np.linalg.qr(rng.standard_normal((d, d)))
W = (U * (np.linspace(1, 0.05, d) ** 2)) @ V.T                    # decaying spectrum, like trained weights

def q(W, bits, g=64):                                              # symmetric group quantizer
    Wg = W.reshape(-1, g); s = np.abs(Wg).max(1, keepdims=True) / (2 ** (bits - 1) - 1)
    return (np.round(Wg / s).clip(-(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) * s).reshape(W.shape)
def svd_r(M, r):
    u, sv, vt = np.linalg.svd(M, full_matrices=False); return (u[:, :r] * sv[:r]) @ vt[:r]
rel = lambda M: np.linalg.norm(M) / np.linalg.norm(W)

for bits in (4, 2):
    qlora = rel(W - q(W, bits))
    BA = np.zeros_like(W)
    for _ in range(5): Qb = q(W - BA, bits); BA = svd_r(W - Qb, r)
    loftq = rel(W - (Qb + BA))
    P = svd_r(W, r); pissa = rel(W - (P + q(W - P, bits)))
    print(f"{bits}-bit, r={r}: init error  QLoRA {qlora:.4f} | LoftQ {loftq:.4f} | PiSSA (quantized residual) {pissa:.4f}")
```

```text
4-bit, r=32: init error  QLoRA 0.1078 | LoftQ 0.0931 | PiSSA (quantized residual) 0.1000
2-bit, r=32: init error  QLoRA 0.7176 | LoftQ 0.6830 | PiSSA (quantized residual) 0.6658
```

On this synthetic matrix the initial gains are modest — a rank-32 adapter can only cancel the low-rank part of a mostly full-rank quantization error — but they are largest at 2 bits, where they matter, and the papers report that the better starting point compounds during fine-tuning: LoftQ and PiSSA beat QLoRA by wide margins on 2–3-bit bases after training, not just at step 0.

<details class="walk" id="walk-loftq" data-walk="kd/loftq"><summary>LoftQ and PiSSA: start the adapter with something useful</summary></details>

## Serving many adapters

When one base model serves many fine-tunes, adapters are kept *unmerged* and applied per request: **S-LoRA** and **Punica** batch requests for different adapters through the same base GEMM plus a gathered, segmented low-rank kernel, holding thousands of adapters in host memory. vLLM, SGLang and TensorRT-LLM support this, including on quantized bases — the case where unmerged adapters on an NF4/INT4/FP8 base are exactly what you want.

<div class="callout ponder"><span class="ct">Open question</span>
<p>LoRA works because fine-tuning updates have low intrinsic rank. Quantization error does not — it is closer to full-rank noise. Yet low-rank adapters (LoftQ, LQER, SVDQuant) recover much of it. Is the part of quantization error that matters to the loss low-rank, even when the error itself is not?</p>
</div>

## Key Takeaways

- LoRA trains a rank-r update BA on a frozen W (B starts at zero) and merges it away for inference.
- QLoRA stores the base in NF4 with double-quantized scales (≈ 4.127 bits per weight) and pages optimizer states — 70 B fine-tuning on one GPU.
- Merge adapters into the BF16 weights and re-quantize with a calibrated method; never merge into NF4/INT4 weights.
- DoRA separates magnitude and direction; AdaLoRA reallocates rank globally; LoRA+ uses a 16× larger learning rate for B.
- LoftQ and PiSSA initialise adapters to cancel quantization error, which matters most at 2–3-bit bases.

## Check Yourself

<details class="check"><summary>A 4096 × 4096 projection gets a rank-16 LoRA. How many trainable parameters, and what fraction?</summary>
<p>16 × (4096 + 4096) = 131 072, i.e. 0.78 % of the 16.8 M weights.</p></details>
<details class="check"><summary>Why is B initialised to zero rather than A?</summary>
<p>Either makes $BA = 0$ at the start, but if A were zero, gradients to B (which depend on Ax) would be zero and only A would learn at first; with B = 0 and A random, B receives useful gradients immediately ($\partial L/\partial B \propto (Ax)^\top$) and A starts learning as soon as B is non-zero.</p></details>
<details class="check"><summary>How does double quantization reduce NF4’s overhead from 0.5 to about 0.127 bits per weight?</summary>
<p>Each block of 64 weights has an FP32 absmax (32/64 = 0.5 bits/weight). Quantizing those scales to 8 bits in blocks of 256 costs 8/64 = 0.125 bits plus one FP32 second-level scale per 256 × 64 weights (≈ 0.002 bits).</p></details>
<details class="check"><summary>You fine-tuned with QLoRA and must ship an INT4 GPTQ model. What is the order of operations?</summary>
<p>Merge the adapter into the original BF16 base (W + (α/r)BA), then run GPTQ (or AWQ) on the merged BF16 model with calibration data from your fine-tuning domain, then evaluate the quantized model on the fine-tuning task.</p></details>
<details class="check"><summary>Why does LoftQ matter more at 2 bits than at 4 bits?</summary>
<p>At 4 bits the quantization residual is small and a zero-initialised adapter can learn it during fine-tuning; at 2 bits the residual is large enough to damage the starting model badly, so starting with an adapter that already cancels its dominant low-rank part gives fine-tuning a far better initial point.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| LoRA | Hu et al., ICLR 2022 | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) | Low-rank adaptation |
| QLoRA | Dettmers et al., NeurIPS 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | NF4, double quantization, paged optimizers |
| DoRA | Liu et al., ICML 2024 | [arXiv:2402.09353](https://arxiv.org/abs/2402.09353) | Magnitude/direction decomposition |
| AdaLoRA | Zhang et al., ICLR 2023 | [arXiv:2303.10512](https://arxiv.org/abs/2303.10512) | Adaptive rank budget |
| LoRA+ | Hayou et al., ICML 2024 | [arXiv:2402.12354](https://arxiv.org/abs/2402.12354) | Different learning rates for A and B |
| rsLoRA | Kalajdzievski, 2023 | [arXiv:2312.03732](https://arxiv.org/abs/2312.03732) | α/√r scaling |
| LoftQ | Li et al., ICLR 2024 | [arXiv:2310.08659](https://arxiv.org/abs/2310.08659) | Quantization-aware LoRA init |
| PiSSA | Meng et al., NeurIPS 2024 | [arXiv:2404.02948](https://arxiv.org/abs/2404.02948) | Principal-component init |
| QA-LoRA | Xu et al., ICLR 2024 | [arXiv:2309.14717](https://arxiv.org/abs/2309.14717) | Group-wise adapters that merge into INT4 |
| S-LoRA | Sheng et al., MLSys 2024 | [arXiv:2311.03285](https://arxiv.org/abs/2311.03285) | Serving thousands of adapters |
| Punica | Chen et al., MLSys 2024 | [arXiv:2310.18547](https://arxiv.org/abs/2310.18547) | Segmented multi-LoRA kernels |

---

**Next:** [Chapter 13 — Sparsity Patterns](13_sparsity.md) — the second big lever: doing less work by skipping zeros, and why the pattern of the zeros matters more than how many there are.

[← Back to Contents](./README.md)
