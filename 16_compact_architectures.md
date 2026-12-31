---
title: "Reparameterization, Compact Blocks & NAS"
description: "Designing models that are cheap from the start: structural reparameterization (RepVGG, Diverse Branch Block, OREPA, MobileOne) and its quantization caveat, depthwise-separable and grouped convolutions, inverted residuals and squeeze-excite, compound scaling, hardware-aware neural architecture search (DARTS, ProxylessNAS, Once-for-All), and attention designs that shrink the KV cache."
techniques: [repvgg, dbb, orepa, dwsep, invres, nas, effattn, qarep, ghost, slim]
related:
  - { id: vision, why: "MobileNet, EfficientNet and vision transformers in depth." }
  - { id: langmod-attn, why: "GQA, MQA, MLA and sparse attention for LLMs." }
  - { id: models, why: "How architectures evolved across generations." }
---

[← Back to Contents](./README.md)

# Reparameterization, Compact Blocks & NAS

> **The one-sentence version:** The cheapest model to deploy is one designed for deployment — train with rich structure that collapses into a plain, fast graph (reparameterization), build from operations whose cost grows slowly (depthwise convolutions, inverted residuals, shared KV heads), and let a search find the shape that runs fastest on the actual chip.

Every other chapter compresses a model someone else designed. This one is about stage 0 of the pipeline: architecture choices that make later compression easier or unnecessary. Many of them pre-date the techniques they now combine with — and some of them (reparameterization in particular) interact with quantization in ways worth knowing before you ship.

## Structural reparameterization: RepVGG

{% include spec.html id="repvgg" %}

Multi-branch blocks (ResNet, Inception) train better than plain stacks; plain stacks of 3×3 convolutions run faster — one kernel, no branch synchronisation, no extra memory traffic for the residual. **RepVGG** (Ding et al., 2021) gets both: train each block as three parallel branches — 3×3 conv + BN, 1×1 conv + BN, identity + BN — and, after training, **fold** them into a single 3×3 conv. Every branch is linear between the input and the sum, so the fusion is exact: fold each BN into its conv (Chapter 18), pad the 1×1 kernel to 3×3 by putting it in the centre, write the identity as a 3×3 kernel with a 1 at the centre of each channel’s own slice, and add the kernels and biases.

{% include pfig.html id="repvgg" %}

```python
import torch, torch.nn as nn
torch.manual_seed(0)
C = 16
def conv_bn(k):
    m = nn.Sequential(nn.Conv2d(C, C, k, padding=k // 2, bias=False), nn.BatchNorm2d(C))
    with torch.no_grad():                                   # give BN non-trivial statistics
        m[1].running_mean.uniform_(-0.5, 0.5); m[1].running_var.uniform_(0.5, 2); m[1].weight.uniform_(0.5, 1.5); m[1].bias.uniform_(-0.2, 0.2)
    return m
b3, b1, bid = conv_bn(3), conv_bn(1), nn.BatchNorm2d(C)
with torch.no_grad():
    bid.running_mean.uniform_(-0.5, 0.5); bid.running_var.uniform_(0.5, 2); bid.weight.uniform_(0.5, 1.5); bid.bias.uniform_(-0.2, 0.2)
for m in (b3, b1, bid): m.eval()

def fold(kernel, bn):                                       # BN(conv(x)) -> conv'(x) + b'
    std = (bn.running_var + bn.eps).sqrt()
    return kernel * (bn.weight / std).reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * bn.weight / std

k3, c3 = fold(b3[0].weight, b3[1])
k1, c1 = fold(nn.functional.pad(b1[0].weight, [1, 1, 1, 1]), b1[1])          # 1x1 -> centre of a 3x3
ident = torch.zeros(C, C, 3, 3); ident[range(C), range(C), 1, 1] = 1.0
kid, cid = fold(ident, bid)
fused = nn.Conv2d(C, C, 3, padding=1)
with torch.no_grad(): fused.weight.copy_(k3 + k1 + kid); fused.bias.copy_(c3 + c1 + cid)

x = torch.randn(4, C, 32, 32)
with torch.no_grad():
    y_train_form = b3(x) + b1(x) + bid(x)
    y_deploy_form = fused(x)
print(f"max |multi-branch - fused| = {(y_train_form - y_deploy_form).abs().max().item():.2e}")
print("parameters: three branches", sum(p.numel() for m in (b3, b1, bid) for p in m.parameters()), "-> one 3x3 conv", sum(p.numel() for p in fused.parameters()))
```

```text
max |multi-branch - fused| = 3.34e-06
parameters: three branches 2656 -> one 3x3 conv 2320
```

The deployed RepVGG is a VGG-style stack of 3×3 convs and ReLUs — the shape that NPUs, DSPs and dataflow fabrics run best (Chapter 19), and a single-path network that makes BN folding, fusion and memory planning trivial. RepVGG was reported as the first plain architecture above 80 % ImageNet top-1; **MobileOne** (Apple, 2023) applied the idea to mobile backbones with sub-millisecond latency on an iPhone 12 (reported).

<div class="callout pitfall"><span class="ct">Pitfall — reparameterized models can quantize badly</span>
<p>Fusing three branches with different BN statistics produces kernels and activations with much wider, outlier-prone ranges than any branch had. RepVGG-style models were reported to lose a large amount of accuracy under standard INT8 PTQ. QARepVGG (Chu et al., 2022) fixes the training-time structure (removing the BN on the identity branch, adding a post-sum BN, among others) so the fused model quantizes well; otherwise, use CLE (Chapter 6) and QAT on the fused graph.</p>
</div>

<div class="lab" data-lab="rep" id="lab-rep"><noscript>Interactive lab: A 3 × 3 branch, a 1 × 1 branch and a skip, added up into one kernel that gives the same answer.</noscript></div>

<details class="walk" id="walk-repvgg" data-walk="net/repvgg"><summary>RepVGG: train three branches, ship one</summary></details>

### Reparameterize so that it still quantizes: QARepVGG

{% include spec.html id="qarep" %}

Chu et al. traced the INT8 collapse to variance. Each RepVGG branch ends in its own BatchNorm, so each is scaled up separately. When the branches are folded, the sum has channels whose weights are far larger than others. The remedy is a change of the *training* block: no BatchNorm in the identity and 1×1 branches, one BatchNorm **after** the sum. The fold still works, because the final BatchNorm folds like any other.

```python
import numpy as np
rng = np.random.default_rng(0); C = 64
k3, k1 = rng.standard_normal((C, C, 3, 3)) * .02, rng.standard_normal((C, C)) * .05
var_id = 10 ** rng.uniform(-5, 1, C)                                  # running variance at the identity BN: a few channels are almost dead
I = np.zeros((C, C, 3, 3)); I[range(C), range(C), 1, 1] = 1; P = np.zeros_like(I); P[:, :, 1, 1] = k1
rep = k3 + P + I / np.sqrt(var_id + 1e-5)[:, None, None, None]       # RepVGG: BN inside the identity branch scales it by 1/std
qa = k3 + P + I; qa = qa / np.sqrt(qa.reshape(C, -1).var(1) * C * 9)[:, None, None, None]     # QARepVGG: a single BN after the sum
for n, W in (("RepVGG  ", rep), ("QARepVGG", qa)):
    r = np.abs(W).reshape(C, -1).max(1); s = r.max() / 127; e = np.round(W / s) * s - W
    per = (e ** 2).reshape(C, -1).sum(1) / (W ** 2).reshape(C, -1).sum(1)
    print(f"{n} channel range max/min {r.max() / r.min():6.1f}x | per-tensor INT8: worst channel error {per.max():.4f}, median {np.median(per):.4f}")
```

```text
RepVGG   channel range max/min  639.8x | per-tensor INT8: worst channel error 1.0000, median 0.0046
QARepVGG channel range max/min    1.1x | per-tensor INT8: worst channel error 0.0025, median 0.0023
```

YOLOv6 adopted the same line of thought, and quantization-friendly blocks are now a design requirement for edge detectors. If you already have a trained RepVGG, per-channel weights and partial quantization (find the bad layers, keep them at FP16) are the emergency repair.

<details class="walk" id="walk-qarep" data-walk="net/qarep"><summary>QARepVGG: why the merged kernel is hard to quantize</summary></details>

## Diverse Branch Block

{% include spec.html id="dbb" %}

If three branches help, why not more? The **Diverse Branch Block** (Ding et al., 2021) uses a richer set — $k\times k$, $1\times1$, $1\times1 \rightarrow k\times k$, $1\times1 \rightarrow$ average pooling — all of which still collapse into one $k\times k$ conv through six equivalence transforms:

| Transform | Collapses |
|---|---|
| 1 · conv–BN fusion | a conv followed by BN |
| 2 · branch addition | parallel convs with the same output shape |
| 3 · sequential conv | a 1×1 conv followed by a k×k conv (when padding is handled) |
| 4 · depth concatenation | grouped branches concatenated along channels |
| 5 · average pooling | a k×k average pool is a conv with constant kernel 1/k² |
| 6 · multi-scale | 1×1, 1×k, k×1 kernels zero-padded to k×k |

DBB is a drop-in replacement for any $k\times k$ conv during training, reported to add 0.5–1.5 % ImageNet top-1 to standard backbones at **zero** inference cost.

<details class="walk" id="walk-dbb" data-walk="net/dbb"><summary>Diverse Branch Block: more kinds of branches that still merge</summary></details>

## OREPA: reparameterize while training

{% include spec.html id="orepa" %}

The catch of DBB is training cost: every branch runs during training, with its own BN, so memory and time grow with branch count. **OREPA** (Hu et al., 2022) observes that the non-linearity of training-time BN is what stops the branches being merged *during* training; replace each branch’s BN with a learnable linear scaling (plus a single BN after the merged conv) and the whole block can be squeezed into one conv **online**, every iteration — reported about 70 % less training memory and roughly 2× faster training than DBB at similar accuracy.

<details class="walk" id="walk-orepa" data-walk="net/orepa"><summary>OREPA: merge the kernels before the convolution, during training</summary></details>

## Depthwise-separable and grouped convolutions

{% include spec.html id="dwsep" %}

A standard $k\times k$ convolution from $C_\text{in}$ to $C_\text{out}$ channels costs $k^2 C_\text{in} C_\text{out}$ MACs per output pixel. A **depthwise-separable** convolution splits it into a per-channel $k\times k$ **depthwise** conv ($k^2 C_\text{in}$) and a $1\times1$ **pointwise** conv ($C_\text{in} C_\text{out}$):

$$\frac{\text{separable}}{\text{standard}} = \frac{1}{C_\text{out}} + \frac{1}{k^2}\;\approx\; \frac19 \text{ for } 3\times3.$$

**Grouped** convolutions (ResNeXt) sit in between: $g$ groups cost $1/g$ of the standard conv, and **channel shuffle** (ShuffleNet) mixes information between groups so stacked grouped convs do not become $g$ independent networks.

```python
for C in (32, 128, 512):
    k, H = 3, 56
    std = k * k * C * C * H * H
    sep = (k * k * C + C * C) * H * H
    print(f"C={C:3d}: standard 3x3 {std / 1e6:8.1f} M MACs | depthwise-separable {sep / 1e6:7.1f} M MACs "
          f"({sep / std:.3f} = 1/C + 1/9 = {1 / C + 1 / 9:.3f}) | arithmetic intensity of the depthwise part: {2 * k * k * C * H * H / ((C * H * H * 2) * 1):.1f} FLOP/byte (INT8)")
```

```text
C= 32: standard 3x3     28.9 M MACs | depthwise-separable     4.1 M MACs (0.142 = 1/C + 1/9 = 0.142) | arithmetic intensity of the depthwise part: 9.0 FLOP/byte (INT8)
C=128: standard 3x3    462.4 M MACs | depthwise-separable    55.0 M MACs (0.119 = 1/C + 1/9 = 0.119) | arithmetic intensity of the depthwise part: 9.0 FLOP/byte (INT8)
C=512: standard 3x3   7398.8 M MACs | depthwise-separable   836.5 M MACs (0.113 = 1/C + 1/9 = 0.113) | arithmetic intensity of the depthwise part: 9.0 FLOP/byte (INT8)
```

The last column is the catch. The depthwise conv does very little arithmetic per byte moved — it is memory-bound on GPUs and under-utilises systolic arrays built for large dot products. Depthwise-separable networks are FLOP-efficient, not always latency-efficient: on a GPU, a regular conv with more FLOPs can be faster. That is why later mobile designs (MobileNetV4, FBNet, RepVGG-style blocks) mix them with regular convs according to *measured* latency.

<details class="walk" id="walk-dwsep" data-walk="net/dwsep"><summary>Depthwise-separable convolution: filter first, mix afterwards</summary></details>

### Cheap features: GhostNet and partial convolution

{% include spec.html id="ghost" %}

Look at the feature maps of a trained CNN and many are near-copies of others. Two designs exploit that:

- **Ghost module** (Han et al., 2020): compute half of the channels with an ordinary convolution and derive the other half from them with a cheap depthwise 3×3.
- **Partial convolution, PConv** (Chen et al., 2023, FasterNet): apply a regular 3×3 convolution to only a quarter of the channels and pass the rest through untouched, then mix with pointwise layers.

They answer different hardware. Ghost lowers FLOPs and suits mobile CPUs. PConv was motivated by the observation that depthwise convolutions have few FLOPs but run at low FLOP/s, because they move so much memory per operation. On GPUs and many NPUs, a regular convolution over few channels is the faster choice, and it has no depthwise ranges to upset an INT8 quantizer.

<details class="walk" id="walk-ghost" data-walk="net/ghost"><summary>GhostNet and partial convolution: cheap copies of a few real features</summary></details>

## Inverted residuals, squeeze-excite and compound scaling

{% include spec.html id="invres" %}

**MobileNetV2** (Sandler et al., 2018) built the standard mobile block: **expand** with a 1×1 conv (ratio ~6), **depthwise** 3×3, **project** back with a *linear* 1×1 (no ReLU — a ReLU in the narrow space destroys information), with the residual connecting the *narrow* ends — an *inverted* residual. **Squeeze-and-excitation** (Hu et al., 2018) adds a cheap channel attention: global-average-pool, two small FC layers, a sigmoid gate per channel. **EfficientNet** (Tan & Le, 2019) scaled a searched base network with one coefficient $\phi$ for depth $\alpha^\phi$, width $\beta^\phi$ and resolution $\gamma^\phi$, with $\alpha\beta^2\gamma^2 \approx 2$ ($\alpha = 1.2, \beta = 1.1, \gamma = 1.15$) so each step of $\phi$ roughly doubles FLOPs. **MobileNetV4** (2024) unified the zoo into one *Universal Inverted Bottleneck* (optional depthwise convs before and after the expansion) and added a mobile-optimised multi-query attention, searched to be fast across CPUs, DSPs, GPUs, the Apple Neural Engine and Edge TPUs.

<details class="walk" id="walk-invres" data-walk="net/invres"><summary>Inverted residual with squeeze-and-excitation: widen, filter, weigh, narrow</summary></details>

## Neural architecture search

{% include spec.html id="nas" %}

NAS automates the choices above: a **search space** (operations, kernel sizes, expansion ratios, depths, widths), a **search strategy**, and a **performance estimator**. The history is a story of cost falling by orders of magnitude:

| Generation | Example | Strategy | Cost |
|---|---|---|---|
| RL / evolution, train every candidate | NASNet (2018), AmoebaNet | controller samples, child trains | thousands of GPU-days |
| Hardware-in-the-loop RL | MnasNet (2019) | reward $= \text{accuracy}\times(\text{latency}/\text{target})^w$, measured on a phone | hundreds of GPU-days |
| Differentiable | DARTS (2019), ProxylessNAS (2019) | softmax over candidate ops, architecture weights trained by gradient; ProxylessNAS adds a latency loss | 1–10 GPU-days |
| One-shot supernet | Once-for-All (2020) | train one weight-sharing supernet once (progressive shrinking), then *extract* subnets per device with an accuracy/latency predictor | train once, specialise in minutes |

<figure class="algo" data-intro="DARTS-style differentiable search with a hardware latency term (as in ProxylessNAS / FBNet).">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Differentiable, latency-aware architecture search</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>supernet with candidate ops O per edge, latency look-up table LAT[op] measured on the target, weight λ</div>
<ol class="algo-lines">
<li data-note="Each edge mixes all candidate operations with a softmax over architecture parameters α.">mixed(x) ← Σ_o softmax(α)_o · o(x)</li>
<li data-note="Expected latency is differentiable too: a softmax-weighted sum of per-op latencies measured once on the device.">E[LAT] ← Σ_edges Σ_o softmax(α)_o · LAT[o]</li>
<li data-note="Alternate: update network weights w on training data…">repeat:  w ← w − η ∇_w ℒ_train(w, α)</li>
<li class="i1" data-note="…and architecture parameters α on validation data, with the latency penalty.">α ← α − η ∇_α [ℒ_val(w, α) + λ · E[LAT]]</li>
<li data-note="Discretise: keep the strongest op on each edge, then train the derived network from scratch (or fine-tune).">derive: op* ← argmax_o α_o per edge ; retrain</li>
</ol>
<div class="algo-sig"><b>out</b>an architecture on the accuracy–latency frontier for that device</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

```python
# How many sub-networks does a Once-for-All supernet contain?
kernels, expands, depths, units = (3, 5, 7), (3, 4, 6), (2, 3, 4), 5
per_layer = len(kernels) * len(expands)
per_unit = sum(per_layer ** d for d in depths)
print(f"choices per layer: {per_layer}; per unit (depth 2-4): {per_unit:,}; whole network: {per_unit ** units:.2e} sub-networks")
```

```text
choices per layer: 9; per unit (depth 2-4): 7,371; whole network: 2.18e+19 sub-networks
```

For LLMs, NAS appears in narrower forms: searching width/depth configurations for pruned models (Minitron’s candidate architectures, ModelOpt’s NAS), choosing hybrid layer patterns (which layers are attention vs SSM), and latency-aware selection of attention variants — the next section.

<details class="walk" id="walk-nas" data-walk="net/nas"><summary>Architecture search with a latency term</summary></details>

## One network, many widths: slimmable and once-for-all

{% include spec.html id="slim" %}

A phone app must run on last year’s flagship and on a five-year-old budget model. Instead of training one network per device, train one that works at every width. **Universally slimmable networks** (Yu & Huang, 2019) sample widths at each training step, always including the smallest and largest (the *sandwich rule*), and distil the full network into the smaller ones. **Once-for-all** (Cai et al., 2020) extends the choice to depth, kernel size and resolution, then searches for the best sub-network per device without retraining. Each width has its own activation statistics, so BatchNorm must be re-estimated for the one you choose ([Chapter 6](06_classic_ptq.md)).

{% include pfig.html id="ofa" %}

The idea returned in LLMs: **MatFormer**, used in Gemma 3n, nests a smaller feed-forward layer inside a larger one, so one checkpoint contains several models.

<details class="walk" id="walk-slim" data-walk="net/slim"><summary>Slimmable and once-for-all: small networks inside a large one</summary></details>

## Efficient attention

{% include spec.html id="effattn" %}

For LLMs, the architectural choice with the largest deployment impact is how much **KV cache** each token costs. Multi-head attention stores a key and a value per head per layer; the alternatives shrink that by design:

```python
def kv_bytes_per_token(layers, heads, d_head, kind, groups=8, latent=512, rope=64, bytes_per=2):
    per_layer = {"MHA": 2 * heads * d_head,
                 f"GQA-{groups}": 2 * groups * d_head,
                 "MQA": 2 * d_head,
                 "MLA": latent + rope}[kind]                     # MLA caches one compressed latent + a RoPE key
    return layers * per_layer * bytes_per
for heads in (64, 128):
    base = kv_bytes_per_token(80, heads, 128, "MHA")
    row = []
    for kind in ("MHA", "GQA-8", "MQA", "MLA"):
        b = kv_bytes_per_token(80, heads, 128, kind)
        row.append(f"{kind} {b / 1024:7.1f} KiB ({base / b:4.0f}x)")
    print(f"80 layers, {heads} heads x 128, BF16: " + " | ".join(row))
```

```text
80 layers, 64 heads x 128, BF16: MHA  2560.0 KiB (   1x) | GQA-8   320.0 KiB (   8x) | MQA    40.0 KiB (  64x) | MLA    90.0 KiB (  28x)
80 layers, 128 heads x 128, BF16: MHA  5120.0 KiB (   1x) | GQA-8   320.0 KiB (  16x) | MQA    40.0 KiB ( 128x) | MLA    90.0 KiB (  57x)
```

- **MQA** (Shazeer, 2019) shares one K/V head across all query heads; **GQA** (Ainslie et al., 2023) shares one per group — the standard since Llama 2 70B. Existing MHA checkpoints can be *uptrained* to GQA with a few percent of the original compute.
- **MLA** (DeepSeek-V2, 2024) caches a low-rank latent (512 dims plus a 64-dim decoupled RoPE key in DeepSeek-V2/V3) and reconstructs K and V from it — tens of times smaller than MHA, while matching or beating it in quality (reported).
- **Sliding-window / local attention** on most layers (Mistral 7B; Gemma 3’s 5:1 local-to-global pattern) bounds the cache for those layers; **linear attention and SSM hybrids** replace it with a fixed-size state (see the companion Language Modelling guide).

These compose with everything else: GQA/MLA shrink the cache by architecture, KV quantization (Chapter 8) by bits, eviction (Chapter 17) by tokens.

<div class="callout ponder"><span class="ct">Open question</span>
<p>Reparameterization trains a richer model than it deploys, and the extra structure provably adds nothing at inference — yet it improves accuracy. Is that purely an optimisation effect (a better-conditioned loss landscape), or does the over-parameterised training path find solutions a plain network cannot reach at all?</p>
</div>

<details class="walk" id="walk-effattn" data-walk="net/effattn"><summary>Grouped-query attention: several queries share one key and value</summary></details>

## Crossing over: architectures that borrowed from each other

- **CNN → transformer.** The inverted bottleneck (expand, transform, project) is the shape of both a MobileNet block and a transformer feed-forward layer. Squeeze-and-excite gating reappears in gated feed-forward units. Mobile ViTs put convolutions back in the early stages, where attention over many tokens is wasteful.
- **Transformer → CNN.** ConvNeXt took large kernels, LayerNorm and GELU from Swin. The price is quantization behaviour: without BatchNorm and ReLU, a ConvNeXt needs the ViT treatment, not the MobileNet one.
- **Shared.** Grouped-query attention and grouped convolution make the same trade: share one part across several others. Nested widths appear as slimmable CNNs and MatFormer LLMs.

## Key Takeaways

- Structural reparameterization trains multi-branch blocks and deploys one fused 3×3 conv — exact because every branch is linear (RepVGG, DBB, OREPA, MobileOne).
- Fused reparameterized kernels can quantize badly; use quantization-friendly variants (QARepVGG), CLE and QAT.
- Depthwise-separable convs cost ≈ 1/9 of a 3×3 conv but are memory-bound; choose blocks by measured latency, not FLOPs.
- Inverted residuals with linear bottlenecks, squeeze-excite and compound scaling define the mobile design space; MobileNetV4 unifies it.
- NAS went from thousands of GPU-days to train-once supernets specialised per device with latency look-up tables.
- For LLMs, the biggest architectural lever is KV-cache size: GQA (4–8×), MLA (tens of ×), local attention.
- Reparameterized blocks need a quantization-aware design (one BatchNorm after the sum), or INT8 collapses.
- PConv beats depthwise convolution on hardware where memory access, not FLOPs, is the limit.
- Slimmable and once-for-all networks serve a range of devices from one set of weights; re-estimate BatchNorm for each width.

## Check Yourself

<details class="check"><summary>Why can RepVGG’s three branches be merged exactly, but not if each branch ended with a ReLU before the sum?</summary>
<p>Each branch (conv + BN, or BN alone) is an affine function of the input, and a sum of affine functions is affine — one conv with summed kernels and biases. A ReLU inside a branch makes it non-linear, and a sum of ReLUs is not a single conv.</p></details>
<details class="check"><summary>How is the identity branch written as a 3×3 convolution?</summary>
<p>A kernel of shape (C, C, 3, 3) that is zero everywhere except weight[i, i, 1, 1] = 1 for every channel i — each output channel copies its own input channel through the centre tap. Its BN is then folded like any other.</p></details>
<details class="check"><summary>A 3×3 conv with 256 input and output channels is replaced by a depthwise-separable conv. What fraction of the MACs remains?</summary>
<p>1/256 + 1/9 ≈ 0.115 — about 11.5 %.</p></details>
<details class="check"><summary>What does Once-for-All do differently from DARTS?</summary>
<p>DARTS searches once for one target and then retrains the derived network. Once-for-All trains a single weight-sharing supernet (with progressive shrinking so that subnets are good without retraining), then extracts a specialised subnet for each device and latency budget using predictors — the expensive training is amortised over all deployments.</p></details>
<details class="check"><summary>For 80 layers, 64 heads of dimension 128 in BF16, how much KV cache does one token cost with MHA, GQA-8 and MLA (512 + 64)?</summary>
<p>MHA: 80 × 2 × 64 × 128 × 2 B = 2.5 MiB; GQA-8: 80 × 2 × 8 × 128 × 2 B = 320 KiB; MLA: 80 × 576 × 2 B = 90 KiB (≈ 28× smaller than MHA).</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| RepVGG | Ding et al., CVPR 2021 | [arXiv:2101.03697](https://arxiv.org/abs/2101.03697) | Structural reparameterization |
| Diverse Branch Block | Ding et al., CVPR 2021 | [arXiv:2103.13425](https://arxiv.org/abs/2103.13425) | Six equivalence transforms |
| OREPA | Hu et al., CVPR 2022 | [arXiv:2204.00826](https://arxiv.org/abs/2204.00826) | Online reparameterization |
| MobileOne | Vasu et al., CVPR 2023 | [arXiv:2206.04040](https://arxiv.org/abs/2206.04040) | Mobile reparameterized backbone |
| Make RepVGG Greater Again: A Quantization-aware Approach | Chu et al., 2022 | [arXiv:2212.01593](https://arxiv.org/abs/2212.01593) | Quantization-friendly reparam |
| MobileNets | Howard et al., 2017 | [arXiv:1704.04861](https://arxiv.org/abs/1704.04861) | Depthwise-separable convs |
| Xception | Chollet, CVPR 2017 | [arXiv:1610.02357](https://arxiv.org/abs/1610.02357) | Separable convolutions |
| ShuffleNet | Zhang et al., CVPR 2018 | [arXiv:1707.01083](https://arxiv.org/abs/1707.01083) | Grouped convs + channel shuffle |
| MobileNetV2 | Sandler et al., CVPR 2018 | [arXiv:1801.04381](https://arxiv.org/abs/1801.04381) | Inverted residuals, linear bottlenecks |
| Squeeze-and-Excitation Networks | Hu et al., CVPR 2018 | [arXiv:1709.01507](https://arxiv.org/abs/1709.01507) | Channel attention |
| EfficientNet | Tan & Le, ICML 2019 | [arXiv:1905.11946](https://arxiv.org/abs/1905.11946) | Compound scaling |
| MobileNetV4 | Qin et al., 2024 | [arXiv:2404.10518](https://arxiv.org/abs/2404.10518) | Universal Inverted Bottleneck |
| MnasNet | Tan et al., CVPR 2019 | [arXiv:1807.11626](https://arxiv.org/abs/1807.11626) | Hardware-in-the-loop NAS |
| DARTS | Liu, Simonyan & Yang, ICLR 2019 | [arXiv:1806.09055](https://arxiv.org/abs/1806.09055) | Differentiable search |
| ProxylessNAS | Cai, Zhu & Han, ICLR 2019 | [arXiv:1812.00332](https://arxiv.org/abs/1812.00332) | Latency-aware differentiable NAS |
| Once-for-All | Cai et al., ICLR 2020 | [arXiv:1908.09791](https://arxiv.org/abs/1908.09791) | Train once, specialise per device |
| Fast Transformer Decoding (MQA) | Shazeer, 2019 | [arXiv:1911.02150](https://arxiv.org/abs/1911.02150) | Multi-query attention |
| GQA | Ainslie et al., EMNLP 2023 | [arXiv:2305.13245](https://arxiv.org/abs/2305.13245) | Grouped-query attention, uptraining |
| DeepSeek-V2 (MLA) | DeepSeek-AI, 2024 | [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) | Multi-head latent attention |
| Make RepVGG Greater Again (QARepVGG) | Chu et al., AAAI 2024 | [arXiv:2212.01593](https://arxiv.org/abs/2212.01593) | Quantization-friendly reparameterization |
| GhostNet | Han et al., CVPR 2020 | [arXiv:1911.11907](https://arxiv.org/abs/1911.11907) | Ghost module |
| Run, Don’t Walk: Chasing Higher FLOPS (FasterNet) | Chen et al., CVPR 2023 | [arXiv:2303.03667](https://arxiv.org/abs/2303.03667) | Partial convolution |
| Universally Slimmable Networks | Yu & Huang, ICCV 2019 | [arXiv:1903.05134](https://arxiv.org/abs/1903.05134) | Sandwich rule, in-place distillation |
| Once-for-All | Cai et al., ICLR 2020 | [arXiv:1908.09791](https://arxiv.org/abs/1908.09791) | One supernet, many devices |

---

**Next:** [Chapter 17 — Dynamic Inference](17_dynamic_inference.md) — not every input needs the whole network: exits, merged tokens, speculation and evicted caches.

[← Back to Contents](./README.md)
