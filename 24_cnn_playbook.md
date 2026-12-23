---
title: "The CNN Playbook"
description: "A practical path from a trained vision network to a fast deployed one: read the network, choose a datatype the chip supports, INT8 done properly, 4-bit weights, shrinking channels, detectors and segmenters, and the latency traps that no accuracy number shows."
techniques: []
related:
  - { id: vision, why: "The architectures: ResNet, MobileNet, YOLO, ViT." }
  - { id: chips, why: "How NPUs, DSPs and GPUs run convolutions." }
  - { id: inference, why: "Serving and latency measurement." }
---

[← Back to Contents](./README.md)

# The CNN Playbook

> **The one-sentence version:** Look at which layers hold the weights and which do the work, pick the datatype your chip runs natively, get INT8 right before trying anything smaller, and shrink the network itself when bits are not enough.

The rest of the atlas is organised by technique. This chapter is organised by the job: you have a trained classifier, detector or segmenter, and it has to run on a real device by Friday.

## Step 1 — Read the network

Weights, operations and memory sit in different layers of a CNN. Compute the split before you optimise anything.

```python
# MobileNetV2 at 224x224: where are the weights, the operations and the memory peak?
blocks = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]   # expansion, channels, repeats, stride
rows = []; H, C = 112, 32
rows.append(("first conv", 9 * 3 * 32, 9 * 3 * 32 * H * H, 224 * 224 * 3 + H * H * 32))
for t, c, n, s in blocks:
    for i in range(n):
        st = s if i == 0 else 1; E, Ho = C * t, H // st
        if t > 1: rows.append(("pointwise", C * E, C * E * H * H, H * H * (C + E)))
        rows.append(("depthwise", 9 * E, 9 * E * Ho * Ho, H * H * E + Ho * Ho * E))
        rows.append(("pointwise", E * c, E * c * Ho * Ho, Ho * Ho * (E + c))); H, C = Ho, c
rows.append(("pointwise", C * 1280, C * 1280 * H * H, H * H * (C + 1280))); rows.append(("classifier", 1280 * 1000, 1280 * 1000, 2280))
W, M = sum(r[1] for r in rows), sum(r[2] for r in rows)
print(f"{W / 1e6:.2f} M weights, {M / 1e6:.0f} M multiply-adds")
for k in ("first conv", "pointwise", "depthwise", "classifier"):
    w, m = (sum(r[i] for r in rows if r[0] == k) for i in (1, 2)); print(f"  {k:11s} {w / W:5.1%} of weights   {m / M:5.1%} of operations")
peak = max(rows, key=lambda r: r[3]); print(f"largest input + output pair: {peak[3] / 1024:.0f} KB at INT8, layer {rows.index(peak) + 1} of {len(rows)}")
size = lambda f: sum(r[1] * f(r[0]) for r in rows) / 8 / 1e6
print(f"weights: INT8 {size(lambda k: 8):.2f} MB | all INT4 {size(lambda k: 4):.2f} MB | INT4, but depthwise and first at INT8 {size(lambda k: 8 if k in ('depthwise', 'first conv') else 4):.2f} MB")
```

```text
3.47 M weights, 301 M multiply-adds
  first conv   0.0% of weights    3.6% of operations
  pointwise   61.2% of weights   89.1% of operations
  depthwise    1.9% of weights    6.9% of operations
  classifier  36.9% of weights    0.4% of operations
largest input + output pair: 1470 KB at INT8, layer 5 of 53
weights: INT8 3.47 MB | all INT4 1.73 MB | INT4, but depthwise and first at INT8 1.77 MB
```

This small table already makes three decisions for you. Depthwise layers hold almost no weights, so keeping them at 8 bits is nearly free. The pointwise layers do almost all of the work, so pruning channels there is what saves time. The memory peak is near the input, so on a microcontroller you attack resolution or use [patch-based inference](18_graph_optimization.md), not weights.

Then name the kind of network. It predicts what will break:

| Kind | Examples | What breaks first | First remedy |
|---|---|---|---|
| Plain convolutions, BatchNorm, ReLU | ResNet, VGG, RegNet | little at INT8 | per-channel weights, bias correction |
| Depthwise | MobileNet, EfficientNet | depthwise weight ranges; SiLU and H-swish activations | cross-layer equalization, per-channel weights |
| Reparameterized | RepVGG, MobileOne | the folded kernel | a QARep-style block; keep the worst layers at FP16 |
| LayerNorm and GELU | ConvNeXt, ViT, Swin | activations after LayerNorm and softmax | SmoothQuant, log-scale attention |
| Detector or segmenter | YOLO, RetinaNet, DeepLab | the head: box outputs and sigmoid scores | leave the final layers in float |

<div class="lab" data-lab="mbv2" id="lab-mbv2"><noscript>Interactive lab: MobileNetV2 at any width, image size and bit-width: which layers hold the numbers and which do the work.</noscript></div>

## Step 2 — Choose the datatype from the chip

| Device | Runs natively | Start with | Then try |
|---|---|---|---|
| Phone or car NPU | INT8; often INT16 activations; some have INT4 weights | W8A8 | W4A8 if the vendor lists it as *faster*, not only smaller |
| Microcontroller | INT8 | W8A8 with integer-only requantization | fewer channels, patch-based inference |
| NVIDIA GPU (TensorRT) | FP16, INT8, FP8 on recent chips | FP16, then W8A8 | channel pruning; 2:4 sparsity |
| x86 or Arm CPU | INT8 dot products | W8A8 | pruned channels; XNNPACK sparse kernels |
| Apple Neural Engine | FP16, INT8, palettized weights | FP16 or W8A8 | 4- or 6-bit palettes for size |
| FPGA | whatever you build | W4A4 with QAT | per-layer 2 to 8 bits, power-of-two weights |

Two warnings. A smaller weight format that the chip has to unpack in software can be *slower*: a 2026 study measured 1.48 to 21.5 times slowdowns for sub-byte weights on CPUs. And W4A16, the LLM favourite, rarely speeds up a CNN ([Chapter 23](23_cross_over.md)).

## Step 3 — INT8, done properly

{% include recipe.html id="cnn-npu" %}

Do the first three steps even if your tool skips them. When the result is off by more than a point, search in this order:

1. **Preprocessing.** Is calibration using the same resize, colour order and normalisation as deployment? This is the most common cause.
2. **The graph.** Is BatchNorm folded? Do both inputs of every Add and Concat share a sensible scale?
3. **One layer.** Quantize one layer at a time and compare KL ([Chapter 9](09_mixed_precision.md)). Usually two or three layers cause most of the loss. Put them at INT16 or FP16.
4. **Ranges.** Percentile or MSE instead of min–max for activations.
5. **Training.** Only now QAT, starting from the PTQ scales, with a KL loss to the float network.

## Step 4 — Four-bit weights without retraining

{% include recipe.html id="cnn-w4a8" %}

What to expect from our own runs, on {{ site.data.crossover.resnet18.images }} images:

{% include xres.html metric="top1" rows="fp32,w8a8-int8,w4a8-gptq,w4a4-int4-gptq" cap="From FP32 to W4A4 without training" %}

W4A8 roughly halves the file compared with INT8. It speeds things up only if the NPU has a real 4-bit weight path. W4A4 without training cost a few points on ResNet-18 and many on MobileNetV2, and the full ImageNet task is harder than this subset. Plan QAT if you need it.

<div class="callout note"><span class="ct">Side note: a small experiment of ours</span>
We also tried refitting each layer’s weights to cancel the rounding noise of its input, which adds no operations (<a href="https://arxiv.org/abs/2407.06794">ERQ</a> does this for vision transformers). On image classes not used for calibration, it helped ResNet-18 with 3-bit activations (57.9 → 64.1 %) and hurt MobileNetV2 with 4-bit ones (67.9 → 62.9 %), both compared with bias correction. Weights stayed in float, on three class splits of 1,000 images. We do not recommend it as a general step.
</div>

## Step 5 — Make the network smaller

Bits reduce the cost of each operation. If you need more than that, remove operations.

- **Resolution first.** Going from 640 to 512 pixels cuts work by 36 % in one line of code. Measure what it costs you.
- **Channels second.** [DepGraph](14_pruning.md) finds which channels must go together, a latency table decides how many per layer, and distillation brings accuracy back. Round widths to a multiple of 8 or 16, or the chip will pad them for you.
- **Blocks third.** Swap the backbone for one that suits the chip: reparameterized 3×3 stacks for NPUs and FPGAs, partial convolution for GPUs, inverted residuals for mobile CPUs ([Chapter 16](16_compact_architectures.md)).

{% include recipe.html id="cnn-detector" %}

## Detectors and segmenters

Dense prediction networks need a few habits of their own.

- **Leave the decode in float.** Box decoding, distribution-focal-loss softmax and non-maximum suppression are tiny. Quantizing them ruins small objects and saves nothing.
- **Split concatenated outputs.** If boxes (0 to 640) and scores (0 to 1) leave the network as one tensor, they share one INT8 scale, and every score becomes 0. Export them separately.
- **Watch SiLU.** YOLO models use it, and its small negative lobe needs an asymmetric activation grid. Otherwise retrain with ReLU or H-swish.
- **Judge by size.** Report mAP for small, medium and large objects. Average mAP hides a collapse on small ones.
- **Distil the maps, not the pixels.** Use channel-wise or focal distillation ([Chapter 11](11_distillation.md)).
- **Calibrate with empty frames too.** A camera sees nothing interesting most of the time, and activation ranges on empty scenes differ.

```python
import numpy as np
rng = np.random.default_rng(0)
box = rng.uniform(0, 640, (8400, 4)); score = 1 / (1 + np.exp(-rng.normal(-6, 2, (8400, 1))))     # one row per anchor
q = lambda t: np.round(t / (np.abs(t).max() / 127)) * (np.abs(t).max() / 127)
together = q(np.concatenate([box, score], 1))[:, 4:]; apart = q(score)
print(f"scores above 0.25: float {(score > .25).sum()} | shared scale {(together > .25).sum()} | own scale {(apart > .25).sum()}")
```

```text
scores above 0.25: float 74 | shared scale 0 | own scale 75
```

## Latency traps

An accuracy report shows none of these. Profile on the device.

| Trap | Sign | Fix |
|---|---|---|
| Unsupported operator falls back to the CPU | one layer takes a third of the time; copies around it | replace the operator, or move the cut to the start or end |
| Layout transposes between layers | many short “reorder” entries | choose NCHW or NHWC once, as the runtime prefers |
| Q/DQ pairs in the wrong place | the convolution runs in float between two conversions | place Q/DQ as the compiler documents; ModelOpt’s ONNX Autotune searches placements by measured time |
| Odd channel counts | 60 channels as slow as 64 | round to the array width |
| Preprocessing on the CPU | the network takes 4 ms and the frame takes 15 ms | resize and normalise on the GPU, ISP or NPU |
| First-run numbers | the first inference is ten times slower | warm up, then report median and 99th percentile |

## Key Takeaways

- Count weights, operations and memory per layer type first. The three are in different places.
- The kind of network predicts the failure: depthwise weights, folded kernels, LayerNorm activations or detector heads.
- INT8 with folding, equalization, bias correction and good ranges comes first. W4A8 with GPTQ is the next step if the chip has a 4-bit weight path.
- When bits are not enough, lower the resolution, then prune channels in dependency groups and distil.
- Keep detector heads in float and split outputs with different ranges.

## Check Yourself

<details class="check"><summary>Why does keeping all depthwise layers of MobileNetV2 at 8 bits cost so little?</summary>
<p>They hold only about 2 % of the weights, since each filter has nine weights and connects to one channel. The file grows by a few percent, while the layers that are hardest to quantize are protected.</p></details>
<details class="check"><summary>A YOLO export detects nothing after INT8 conversion, though every layer’s error is small. What is a likely cause?</summary>
<p>Boxes and scores were concatenated into one output tensor. The scale must cover pixel coordinates up to 640, so one step is about 5, and all scores between 0 and 1 round to zero. Export the tensors separately or leave the concatenation in float.</p></details>
<details class="check"><summary>Your NPU supports INT4 weights, but W4A8 is no faster than W8A8. Is something broken?</summary>
<p>Probably not. Many NPUs expand 4-bit weights to 8 bits before the same INT8 multipliers. You save storage and weight traffic. A CNN reuses each weight many times, so that traffic was seldom the limit.</p></details>
<details class="check"><summary>Why prune before quantizing and not after?</summary>
<p>Importance scores should rank the network’s own weights, not weights plus rounding noise. Pruning also changes every following tensor, so ranges and roundings chosen earlier would be wrong. Finally, fine-tuning is needed after pruning, and it would discard the learned roundings.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| MobileNetV2 | Sandler et al., CVPR 2018 | [arXiv:1801.04381](https://arxiv.org/abs/1801.04381) | Architecture counted in step 1 |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | The INT8 debugging order |
| Why Sub-4-Bit Vision CNNs Collapse | 2026 | [arXiv:2611.23445](https://arxiv.org/abs/2611.23445) | Unpacking slowdowns on CPUs |
| ERQ | Zhong et al., ICML 2024 | [arXiv:2407.06794](https://arxiv.org/abs/2407.06794) | Refitting weights against activation rounding noise |
| DepGraph | Fang et al., CVPR 2023 | [arXiv:2301.12900](https://arxiv.org/abs/2301.12900) | Group channel pruning |
| Channel-wise Knowledge Distillation | Shu et al., ICCV 2021 | [arXiv:2011.13256](https://arxiv.org/abs/2011.13256) | Recovery for dense prediction |
| TensorRT documentation | NVIDIA | [docs](https://docs.nvidia.com/deeplearning/tensorrt/) | Q/DQ placement |
| Torch-Pruning | Fang et al. | [github](https://github.com/VainF/Torch-Pruning) | Pruning tool |

---

**Next:** [The Table of Techniques](atlas.md): look up any method by data, datatype and target.

[← Back to Contents](./README.md)
