---
title: "Mixed Precision & Sensitivity"
description: "Spending bits where they matter: per-layer sensitivity measurement, Hessian-aware allocation (HAWQ v1–v3) with Hutchinson trace estimation, search-based allocation (HAQ, AutoQuantize) as a knapsack under an effective-bits budget, automatic mixed-precision training, and which layers to keep in high precision."
techniques: [hawq, autoq, amp]
related:
  - { id: langmod-qbench, why: "Which LLM layers are most sensitive in practice." }
  - { id: math, why: "Hessians, traces and Hutchinson’s estimator." }
---

[← Back to Contents](./README.md)

# Mixed Precision & Sensitivity

> **The one-sentence version:** Layers differ by orders of magnitude in how much quantization hurts them, so a model that keeps its few sensitive layers in 8 bits (or BF16) and pushes the rest to 4 or fewer beats any uniform format at the same average size — and the work is measuring sensitivity well and solving a small knapsack.

Uniform quantization assigns every layer the same format. That is convenient for kernels and almost never optimal. The first and last layers, attention output projections, MLP down-projections, routers and the LM head are routinely 10–100× more sensitive than the median layer. Mixed precision exploits this: it is how GGUF’s `_M` mixtures, EXL2’s fractional bit-rates and ModelOpt’s AutoQuantize recipes beat their uniform counterparts.

## Measuring sensitivity

The direct method: quantize **one layer at a time**, keep everything else in full precision, and measure how much the network’s output changes — KL divergence to the original output distribution, or the task loss, on a few hundred samples. It costs one evaluation per (layer, format) pair and captures everything, including interactions with downstream layers. The cheaper proxies:

- **Weight error** $\Vert W - \hat W\Vert^2$ — free, and often misleading: it ignores how much each layer’s output matters.
- **Output error** $\Vert WX - \hat WX\Vert^2$ — needs activations; layer-local.
- **Second order:** expand the loss around the trained weights. The gradient is ≈ 0 at convergence, so $\Delta\mathcal{L} \approx \tfrac12\,\Delta w^\top H\,\Delta w$. For quantization noise that is roughly isotropic within a layer, this is ≈ $\tfrac12\,\frac{\operatorname{Tr}(H_\ell)}{n_\ell}\,\Vert\Delta W_\ell\Vert^2$ — the HAWQ-v2 metric.

The code below trains a small MLP, then compares the measured one-layer-at-a-time loss increase with the Hessian-trace prediction, and uses the measurements to allocate bits under a budget.

```python
import torch, torch.nn as nn, itertools
torch.manual_seed(0)
X = torch.randn(4096, 32); teacher = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 10))
y = teacher(X).argmax(1)
widths = [32, 256, 256, 128, 10]
model = nn.Sequential(*[m for i in range(4) for m in (nn.Linear(widths[i], widths[i + 1]), nn.ReLU())][:-1])
opt = torch.optim.Adam(model.parameters(), 3e-3)
for _ in range(600):
    opt.zero_grad(); loss = nn.functional.cross_entropy(model(X), y); loss.backward(); opt.step()
layers = [m for m in model if isinstance(m, nn.Linear)]
base = nn.functional.cross_entropy(model(X), y).item()
print(f"trained: loss {base:.4f}, accuracy {(model(X).argmax(1) == y).float().mean():.3f}")

def quantize_(W, bits):                                     # symmetric per-channel RTN, in place
    s = W.abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1)
    W.copy_((W / s).round().clamp(-(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) * s)

def loss_with(bits_per_layer):
    saved = [l.weight.detach().clone() for l in layers]
    with torch.no_grad():
        for l, b in zip(layers, bits_per_layer):
            if b < 16: quantize_(l.weight, b)
        L = nn.functional.cross_entropy(model(X), y).item()
        for l, w in zip(layers, saved): l.weight.copy_(w)
    return L

def hutchinson_trace(W, samples=64):                         # Tr(H) = E[v^T H v], Rademacher v
    tr = 0.0
    for _ in range(samples):
        L = nn.functional.cross_entropy(model(X), y)
        g = torch.autograd.grad(L, W, create_graph=True)[0]
        v = torch.randint_like(W, 2) * 2 - 1
        Hv = torch.autograd.grad((g * v).sum(), W)[0]
        tr += (Hv * v).sum().item()
    return tr / samples

print("layer   params   Tr(H)/n    measured dL at 3 bits   predicted 0.5*Tr/n*||dW||^2")
sens = {}
for i, l in enumerate(layers):
    t = hutchinson_trace(l.weight) / l.weight.numel()
    W = l.weight.detach().clone(); Wq = W.clone(); quantize_(Wq, 3)
    pred = 0.5 * t * ((W - Wq) ** 2).sum().item()
    meas = {b: loss_with([b if j == i else 16 for j in range(4)]) - base for b in (2, 3, 4, 8)}
    sens[i] = meas
    print(f"  {i}    {l.weight.numel():6d}   {t:8.2e}   {meas[3]:20.5f}   {pred:25.5f}")

# budgeted allocation: minimise summed measured sensitivity subject to average bits <= budget
sizes = [l.weight.numel() for l in layers]; total = sum(sizes)
for budget in (3.5, 4.0):
    best = min((c for c in itertools.product((2, 3, 4, 8), repeat=4)
                if sum(b * n for b, n in zip(c, sizes)) / total <= budget),
               key=lambda c: sum(sens[i][b] for i, b in enumerate(c)))
    uniform = int(budget)
    print(f"budget {budget} bits/weight: mixed {best} -> loss +{loss_with(best) - base:.4f} | "
          f"uniform INT{uniform} -> loss +{loss_with([uniform] * 4) - base:.4f}")
```

```text
trained: loss 0.0001, accuracy 1.000
layer   params   Tr(H)/n    measured dL at 3 bits   predicted 0.5*Tr/n*||dW||^2
  0      8192   9.90e-05                0.00492                     0.00033
  1     65536   2.76e-06                0.00005                     0.00003
  2     32768   8.65e-06                0.00022                     0.00010
  3      1280   1.94e-03                0.00325                     0.00054
budget 3.5 bits/weight: mixed (4, 3, 4, 8) -> loss +0.0003 | uniform INT3 -> loss +0.0504
budget 4.0 bits/weight: mixed (8, 3, 4, 8) -> loss +0.0001 | uniform INT4 -> loss +0.0007
```

The trace prediction picks out the same two sensitive layers as the measurement (the small first and last layers, in swapped order) without quantizing anything — the point of HAWQ — though its absolute values are off by up to an order of magnitude. And the allocation finds what experience suggests: the small first and last layers are cheap to keep at high precision and buy a disproportionate share of the accuracy, while the large middle layers absorb the low bits.

<div class="lab" data-lab="mix" id="lab-mix"><noscript>Interactive lab: Four layers of a trained network, four choices of bits. Try to beat the best allocation of the same size.</noscript></div>

## Hessian-aware allocation: HAWQ v1–v3

{% include spec.html id="hawq" %}

The HAWQ series (Dong et al., 2019–2021) turned this into a method. **HAWQ-v1** ranks blocks by the top Hessian eigenvalue (power iteration with Hessian-vector products). **HAWQ-v2** shows the **average** curvature, $\operatorname{Tr}(H)/n$, is the better metric, estimates it with Hutchinson’s method, and multiplies it by the quantization perturbation $\Vert\Delta W\Vert^2$ to rank (layer, bit-width) choices — automatically, with no hand-set thresholds. **HAWQ-v3** casts the choice as an **integer linear program** with model size, BOPs (bit-operations) and measured latency as constraints, and generates integer-only (dyadic-scale) kernels.

<figure class="algo" data-intro="HAWQ-v2/v3 bit allocation. Hessian-vector products cost about two backward passes each, so the whole estimate is a few minutes for a CNN.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Hessian-aware mixed-precision allocation (HAWQ-v2/v3)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>trained model, data batch, candidate bit-widths 𝔅 = {2, 4, 8}, budget (size, BOPs or latency)</div>
<ol class="algo-lines">
<li data-note="For every layer (or block) ℓ, estimate the average Hessian trace with Hutchinson: Rademacher vectors v and Hessian-vector products from double backprop.">for each layer ℓ:  T_ℓ ← (1/m) Σ_i v_iᵀ H_ℓ v_i  ;  t_ℓ ← T_ℓ / n_ℓ</li>
<li data-note="For every candidate bit-width, the quantization perturbation of that layer’s weights — cheap, no data.">for b in 𝔅:  Δ_{ℓ,b} ← ‖W_ℓ − Q_b(W_ℓ)‖²</li>
<li class="i1" data-note="Second-order estimate of the loss increase from quantizing layer ℓ to b bits.">Ω_{ℓ,b} ← t_ℓ · Δ_{ℓ,b}</li>
<li data-note="Integer linear program: one-hot choice per layer, minimise total sensitivity, subject to the resource budget. Tiny — solves in milliseconds.">min Σ_{ℓ,b} x_{ℓ,b} Ω_{ℓ,b}  s.t. Σ_{ℓ,b} x_{ℓ,b} · cost(ℓ, b) ≤ budget,  Σ_b x_{ℓ,b} = 1,  x ∈ {0,1}</li>
<li data-note="Quantize with the chosen bits, then (usually) a short QAT to recover; HAWQ-v3 deploys with integer-only, dyadic requantization.">quantize per allocation; optional QAT</li>
</ol>
<div class="algo-sig"><b>out</b>per-layer bit-widths on the size/latency–accuracy frontier</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

<details class="walk" id="walk-hawq" data-walk="ptq/hawq"><summary>Hessian-aware bit allocation: spend bits where the loss is curved</summary></details>

## Search-based allocation: HAQ and AutoQuantize

{% include spec.html id="autoq" %}

When the cost model is complicated — real latency on a specific accelerator, formats with different speeds rather than just different sizes — search replaces the formula. **HAQ** (Wang et al., 2019) trained a reinforcement-learning agent to pick per-layer bits using latency and energy measured on the target hardware, and found that the best policies differ between edge and cloud accelerators. In the LLM era the search is simpler: **NVIDIA ModelOpt’s AutoQuantize** scores every (layer, format) pair — e.g. NVFP4, FP8, BF16 — with a gradient-based sensitivity estimate, then solves the allocation for a target *effective bits* (say 4.8) so that the worst layers stay in FP8. The same knapsack appears in AIMET’s automatic mixed precision, EXL2’s bit-rate allocation and llama.cpp’s per-tensor k-quant mixtures.

```python
# no-run — ModelOpt AutoQuantize (needs a GPU and a model): NVFP4 where safe, FP8 where not
import modelopt.torch.quantization as mtq

model, search_state = mtq.auto_quantize(
    model,
    constraints={"effective_bits": 4.8},                       # average bits over quantized weights
    quantization_formats=[mtq.NVFP4_DEFAULT_CFG, mtq.FP8_DEFAULT_CFG],
    data_loader=calib_loader,
    forward_step=lambda model, batch: model(**batch),
    loss_func=lambda output, batch: output.loss,
    num_calib_steps=64, num_score_steps=128,
)
```

<details class="walk" id="walk-autoq" data-walk="ptq/autoq"><summary>Searching for bit-widths: propose, measure, reward</summary></details>

## Automatic mixed precision for training

{% include spec.html id="amp" %}

“Mixed precision” also names something older and universal: **training** with matmuls in FP16/BF16 while keeping an FP32 master copy of the weights, FP32 accumulation and reductions, and — for FP16 — **dynamic loss scaling** so small gradients do not underflow (Micikevicius et al., 2018). In PyTorch it is two lines:

```python
import torch, torch.nn as nn
torch.manual_seed(0)
model, opt = nn.Linear(256, 256), None
opt = torch.optim.AdamW(model.parameters(), 1e-3)
x = torch.randn(64, 256)

with torch.autocast(device_type="cpu", dtype=torch.bfloat16):    # "cuda" on a GPU; FP16 there needs a GradScaler
    y = model(x)
    loss = y.float().pow(2).mean()                                  # reductions in FP32
loss.backward(); opt.step()
print("activation dtype inside autocast:", y.dtype)
print("master weight dtype            :", model.weight.dtype, "| grad dtype:", model.weight.grad.dtype)
```

```text
activation dtype inside autocast: torch.bfloat16
master weight dtype            : torch.float32 | grad dtype: torch.float32
```

AMP roughly halves activation memory and doubles matmul throughput versus FP32, with no accuracy cost; it is the baseline every low-precision training method in Chapter 10 (FP8, MXFP8, NVFP4 training) extends.

<details class="walk" id="walk-amp" data-walk="qat/amp"><summary>Automatic mixed precision: scale the loss so that small gradients survive</summary></details>

## Which layers to keep high

From published sensitivity studies and production recipes (GGUF mixtures, ModelOpt defaults, SpQR/AWQ analyses), the usual suspects, as of 2026:

| Layer | Why it is sensitive | Common treatment |
|---|---|---|
| Embedding, LM head | First/last; LM head output feeds the softmax directly | BF16/FP8 or 6–8-bit |
| MLP down-projection | Heaviest-tailed input (after SwiGLU) | +1–2 bits, or rotation |
| Attention `v_proj`, `o_proj` | Errors not attenuated by softmax | +1 bit in GGUF `_M` mixes |
| First and last 1–2 transformer blocks | Activation statistics unlike the rest | keep FP8 / 8-bit |
| MoE router / gate | Tiny, but flips expert choice | BF16 |
| Attention BMMs (QKᵀ, PV) | Softmax amplifies logit error | FP8 even in NVFP4 models |
| Depthwise convs, first conv (CNNs) | Few weights per channel; raw pixels | 8-bit, per-channel |

<div class="callout pitfall"><span class="ct">Pitfall</span>
<p>Mixed precision is only free if the kernels are. Every distinct format in a model is another kernel path, another layout, and sometimes a format conversion between layers. Allocate at a coarse grain (whole layers or tensor types), check that the runtime fuses the conversions, and measure latency — not just size — of the mixed model.</p>
</div>

<div class="callout ponder"><span class="ct">Open question</span>
<p>Second-order sensitivity assumes the model sits at a minimum of the training loss. Instruction-tuned and RL-trained LLMs sit at a minimum of a <em>different</em> objective than the calibration loss you measure on. Is that why sensitivity rankings measured on pre-training text transfer poorly to reasoning tasks?</p>
</div>

## Key Takeaways

- Layer sensitivity varies by orders of magnitude; first/last layers, down-projections, routers and the LM head are usual outliers.
- Measure directly (quantize one layer, measure KL or loss) when you can; Hessian trace × perturbation (HAWQ-v2) is a cheap proxy that ranks well.
- Allocation is a small knapsack/ILP under a size, BOPs, latency or effective-bits budget.
- Production tools — AutoQuantize, GGUF `_M` mixes, EXL2 — are all this pattern.
- AMP (BF16/FP16 compute, FP32 master weights) is the default for training and the base for FP8/FP4 training.

## Check Yourself

<details class="check"><summary>Why is the gradient term dropped in the second-order sensitivity estimate?</summary>
<p>At a trained minimum the gradient is approximately zero, so $\Delta L \approx g^\top\Delta w + \tfrac12\Delta w^\top H\,\Delta w$ is dominated by the quadratic term. (For models not at a minimum of the measured loss, this approximation weakens.)</p></details>
<details class="check"><summary>How does Hutchinson’s estimator compute Tr(H) without forming H?</summary>
<p>For random vectors $v$ with $\mathbb{E}[vv^\top] = I$ (Rademacher $\pm1$), $\mathbb{E}[v^\top Hv] = \operatorname{Tr}(H)$. Each $v^\top Hv$ needs one Hessian-vector product, obtained by differentiating $\nabla L\cdot v$ — a second backward pass — so the cost is a few dozen backward passes.</p></details>
<details class="check"><summary>A model has 1 B parameters in its middle layers and 0.1 B in its first and last layers. Keeping the latter at 8 bits and the former at 4 bits gives what average bit-width?</summary>
<p>(1.0·4 + 0.1·8)/1.1 = 4.8/1.1 ≈ 4.36 bits per weight.</p></details>
<details class="check"><summary>Why did HAQ find different bit allocations for edge and cloud accelerators?</summary>
<p>The cost of a layer at a given bit-width depends on the hardware: on a memory-bound edge device, bytes (weights) dominate, so bits are cut from big layers; on a compute-bound cloud accelerator, layers with high arithmetic intensity dominate. The optimal allocation follows the measured cost, not just parameter counts.</p></details>
<details class="check"><summary>Why does FP16 training need loss scaling but BF16 training does not?</summary>
<p>FP16’s smallest normal value is 6.1 × 10⁻⁵, so small gradients underflow; scaling the loss (and therefore gradients) up by a dynamic factor keeps them representable. BF16 has FP32’s exponent range, so underflow is not a problem — only precision is reduced.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| HAWQ | Dong et al., ICCV 2019 | [arXiv:1905.03696](https://arxiv.org/abs/1905.03696) | Hessian eigenvalue ranking |
| HAWQ-V2 | Dong et al., NeurIPS 2020 | [arXiv:1911.03852](https://arxiv.org/abs/1911.03852) | Trace metric, Hutchinson |
| HAWQ-V3 | Yao et al., ICML 2021 | [arXiv:2011.10680](https://arxiv.org/abs/2011.10680) | ILP allocation, integer-only |
| HAQ | Wang et al., CVPR 2019 | [arXiv:1811.08886](https://arxiv.org/abs/1811.08886) | Hardware-in-the-loop RL allocation |
| PyHessian | Yao et al., 2020 | [arXiv:1912.07145](https://arxiv.org/abs/1912.07145) | Hessian spectrum tools |
| Mixed Precision Training | Micikevicius et al., ICLR 2018 | [arXiv:1710.03740](https://arxiv.org/abs/1710.03740) | AMP |
| TensorRT Model Optimizer: AutoQuantize | NVIDIA, 2025–26 | [docs](https://nvidia.github.io/Model-Optimizer/) | Effective-bits search |

---

**Next:** [Chapter 10 — Quantization-Aware Training](10_qat.md) — when post-training methods run out, put the quantizer in the training loop.

[← Back to Contents](./README.md)
