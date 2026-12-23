---
title: "Crossing Over: LLM Methods on CNNs and Back"
description: "Which language-model optimizations work on convolutional networks, which CNN methods live on inside LLM toolkits, and which do not travel. With our own measurements of GPTQ, AWQ, SmoothQuant, Hadamard rotations, NVFP4-style blocks, Wanda and SparseGPT on ResNet and MobileNet."
techniques: []
related:
  - { id: vision, why: "The CNN and ViT architectures used as test subjects here." }
  - { id: langmod-qtech, why: "The same methods in their original LLM setting." }
  - { id: weight-analysis, why: "Look at your own weights before choosing a method." }
---

[← Back to Contents](./README.md)

# Crossing Over: LLM Methods on CNNs and Back

> **The one-sentence version:** A convolution is a linear layer on image patches, so every method that needs only weights and layer inputs moves between CNNs and LLMs; whether it *helps* depends on where each network’s difficulty sits, which is in the weights for CNNs and in the activations for LLMs.

The two communities solved many of the same problems five years apart, with different names. This chapter puts them side by side, tests the popular transfers on real networks, and ends with a short procedure for each direction. Each technique chapter also has its own *Crossing over* section with the details.

## Two networks, two difficulties

| | CNN (ResNet, MobileNet, YOLO) | LLM (dense or MoE decoder) |
|---|---|---|
| Normalisation | BatchNorm: fixed statistics, folds into the weights | LayerNorm or RMSNorm: computed per token, never folds |
| Nonlinearity | ReLU, ReLU6: one-sided, so inputs have a positive mean | GELU, SiLU: both signs, mean near zero |
| Weight reuse | each weight used at up to tens of thousands of positions | each weight used once per token |
| Usual limit | operations, SRAM, energy | memory bandwidth in decode |
| Hard tensor | depthwise weights with very uneven ranges | activations with a few huge channels |
| Typical hardware | NPU, DSP, MCU: fixed scales, integer only | GPU: dynamic scales, float formats |
| Retraining | affordable | mostly not |
| Usual target | W8A8, then W4A8 | FP8, W4A16, NVFP4 W4A4 |

Three consequences follow, and they explain nearly every result below.

1. **The mean matters in CNNs.** With one-sided inputs, a small systematic weight error becomes a shift of the output. LLMs hardly notice.
2. **Outlier methods have little to do in a BatchNorm CNN**, and a lot to do in a ViT or ConvNeXt.
3. **W4A16 is an LLM datatype.** It pays when weights are read once per use. On a CNN it mainly shrinks the file.

## The bridge: unfold

Slide the kernel over the image, flatten each patch into a column, and a convolution becomes $Y = WX$. The step is worked out with code in [Chapter 7](07_llm_weight_only.md#gptq-on-convolutions), including grouped and depthwise layers. Once you have $W$ and $X$, the GPTQ, AWQ, Wanda and SparseGPT of an LLM toolkit are the same few lines of linear algebra.

<div class="lab" data-lab="unfold" id="lab-unfold"><noscript>Interactive lab: Cut an image into patches and watch a convolution become a matrix product.</noscript></div>

## What we measured

We took published ImageNet weights for ResNet-18, MobileNetV2 and ResNet-50, applied each method from scratch, and compared the result with the original network on 1,000 validation images. The metric is **agreement**: how often the compressed network gives the same top answer as the original. The setup is small on purpose, so that you can rerun it on a laptop.

### Weights

{% include xres.html rows="w4-rtn-absmax,w4-rtn-mse,w4-rtn-mse-bc,w4-awq,w4-awq-bc,w4-gptq,w4-gptq-bc,w4-adaround-bc" cap="4-bit weights" %}

{% include xres.html rows="w3-rtn-mse-bc,w3-awq-bc,w3-gptq,w3-gptq-bc,w3-adaround-bc,w2-rtn-mse-bc,w2-gptq-bc" cap="3-bit and 2-bit weights" %}

- **GPTQ transfers completely.** At 4 bits it led on ResNet-18 and tied with AdaRound on MobileNetV2, and its lead over nearest rounding grows as bits shrink. At 3 bits, ResNet-18 with GPTQ keeps {{ site.data.crossover.resnet18.rows["w3-gptq-bc"].top1 }} % top-1, against {{ site.data.crossover.resnet18.rows["w3-rtn-mse-bc"].top1 }} % for nearest rounding with bias correction and {{ site.data.crossover.resnet18.rows.fp32.top1 }} % for the original.
- **Bias correction explains most of the first gap.** An MSE-optimal scale alone was not reliably better than plain absmax, because clipping moves the mean. With the mean repaired, nearest rounding becomes usable at 4 bits.
- **AWQ does not add much.** It protects channels whose activations are far larger than the rest. BatchNorm has already removed that situation, so with bias correction AWQ lands close to plain rounding.
- **Depthwise layers limit every method.** MobileNetV2 is behind ResNet-18 throughout. Nine weights per filter leave little room to compensate.

### Activations

{% include xres.html rows="w8a8-int8,w4a8-gptq,a4-static,a4-smoothquant,a4-hadamard,a4-nvfp4-style,w4a4-int4-gptq,w4a4-nvfp4-style" cap="8-bit and 4-bit activations" %}

The numbers in this list are top-1 accuracy.

- **INT8 costs nothing measurable.** Per-channel weights, one static range per activation tensor, and both networks stay within noise of the original.
- **Plain static 4-bit activations held up better than we expected.** ResNet-18 went from {{ site.data.crossover.resnet18.rows["fp32"].top1 }} % to {{ site.data.crossover.resnet18.rows["a4-static"].top1 }} %, and MobileNetV2 from {{ site.data.crossover.mobilenetv2.rows["fp32"].top1 }} % to {{ site.data.crossover.mobilenetv2.rows["a4-static"].top1 }} %. The first and last layers keep 8 bits.
- **SmoothQuant and rotations did not beat it.** They exist to tame outlier channels, and these networks have few. The rotation did real damage on MobileNetV2 ({{ site.data.crossover.mobilenetv2.rows["a4-hadamard"].top1 }} %). A likely reason is that it mixes one-sided ReLU outputs into signed values, so the unsigned grid loses its advantage. Rotations also add operations to a CNN almost everywhere: [Chapter 8](08_outliers_and_w4a4.md#rotations-on-cnns) lists where they are free.
- **NVFP4-style blocks split the two networks.** They were level with static INT4 on ResNet-18 ({{ site.data.crossover.resnet18.rows["a4-nvfp4-style"].top1 }} %) and clearly behind on MobileNetV2 ({{ site.data.crossover.mobilenetv2.rows["a4-nvfp4-style"].top1 }} %). FP4 codes are signed, so half of them go unused after a ReLU.
- **W4A4 without training is not hopeless.** With GPTQ weights and static INT4 activations, ResNet-18 kept {{ site.data.crossover.resnet18.rows["w4a4-int4-gptq"].top1 }} % and MobileNetV2 {{ site.data.crossover.mobilenetv2.rows["w4a4-int4-gptq"].top1 }} %. Expect a larger loss on the full ImageNet task, and use QAT ([Chapter 10](10_qat.md)) to close it.

### Zeros

{% include xres.html rows="s50-magnitude,s50-wanda,s50-sparsegpt,s70-magnitude,s70-wanda,s70-sparsegpt" cap="One-shot pruning, no retraining" %}

- **SparseGPT transfers best.** With half of the weights removed and no retraining, ResNet-18 kept {{ site.data.crossover.resnet18.rows["s50-sparsegpt"].top1 }} % top-1. Wanda kept {{ site.data.crossover.resnet18.rows["s50-wanda"].top1 }} % and magnitude pruning {{ site.data.crossover.resnet18.rows["s50-magnitude"].top1 }} %. At 70 % sparsity only SparseGPT still works on this network ({{ site.data.crossover.resnet18.rows["s70-sparsegpt"].top1 }} %).
- **The update matters more than the score.** Wanda and magnitude only choose what to remove. SparseGPT also changes the surviving weights to compensate, and that is the part GPTQ shares.
- **MobileNetV2 has no spare weights to give.** At 50 % even SparseGPT falls to {{ site.data.crossover.mobilenetv2.rows["s50-sparsegpt"].top1 }} %. Prune such networks by channel, with fine-tuning, or not at all.

### Does it hold on a larger network?

{% include xres.html nets="resnet18,resnet50" rows="w4-rtn-mse-bc,w4-gptq-bc,w3-rtn-mse-bc,w3-gptq-bc,w8a8-int8,w4a8-gptq,s50-magnitude,s50-sparsegpt,s70-sparsegpt" cap="ResNet-18 and ResNet-50" %}

The main results do, with one exception. ResNet-50 starts from {{ site.data.crossover.resnet50.rows["fp32"].top1 }} % top-1.

- **GPTQ matters more here.** At 4 bits it kept {{ site.data.crossover.resnet50.rows["w4-gptq-bc"].top1 }} %, against {{ site.data.crossover.resnet50.rows["w4-rtn-mse-bc"].top1 }} % for plain rounding with bias correction. At 3 bits the gap is {{ site.data.crossover.resnet50.rows["w3-gptq-bc"].top1 }} % against {{ site.data.crossover.resnet50.rows["w3-rtn-mse-bc"].top1 }} %.
- **W8A8 and W4A8 are again within noise of the original**: {{ site.data.crossover.resnet50.rows["w8a8-int8"].top1 }} % and {{ site.data.crossover.resnet50.rows["w4a8-gptq"].top1 }} %.
- **SparseGPT holds at 50 % but not at 70 %.** It kept {{ site.data.crossover.resnet50.rows["s50-sparsegpt"].top1 }} % at half sparsity, then fell to {{ site.data.crossover.resnet50.rows["s70-sparsegpt"].top1 }} % at 70 %, where ResNet-18 still worked.
- **BatchNorm re-estimation repairs that case.** Re-estimating the statistics on the calibration images brought the 70 % network back to {{ site.data.crossover.resnet50.rows["s70-sparsegpt-bn"].top1 }} %. It is not free: the same step lowers the untouched network to {{ site.data.crossover.resnet50.rows["fp32-bn"].top1 }} %, probably because 256 images of ten classes describe ImageNet poorly. Use more varied images, and only when the statistics have really shifted.

<div class="callout note"><span class="ct">What these numbers can and cannot tell you</span>
<p>Imagenette holds ten easy ImageNet classes, so absolute accuracy is higher than on full ImageNet, and with 1,000 images a difference below about three points can be noise. Every method is a compact reimplementation in one file, not the authors’ code, and AdaRound ran 600 gradient steps per layer where its authors use 10,000. We therefore draw conclusions only from large gaps.</p>
</div>

## Two methods, one name: which GPTQ is it?

If a tool advertises “GPTQ for CNNs”, find out which of two methods it means.

| | GPTQ (Frantar et al., 2022) | GPTQ (Sony Model Compression Toolkit) |
|---|---|---|
| Stands for | a name built from GPT and post-training quantization | **G**radient-based **P**ost-**T**raining **Q**uantization |
| How it rounds | Hessian of layer inputs, one column at a time, closed form | learns rounding by gradient descent against the float network |
| Closest relative | Optimal Brain Quantization | AdaRound, BRECQ |
| Built for | LLMs at W4A16 | CNNs, W8A8 and mixed precision, for edge sensors |
| Time | seconds to minutes per layer, no hyper-parameters to tune | thousands of training steps, learning rate and regulariser to set |
| Watch for | needs convolutions unfolded; many tools accept only linear layers | needs representative images and a GPU |

## LLM → CNN: the transfer list

This list comes from the catalogue. Every technique with a note on convolutional or vision networks appears here with the datatype it was designed for.

<div class="table-wrap" markdown="0">
<table>
<thead><tr><th>Technique</th><th>Designed for</th><th>On CNNs</th></tr></thead>
<tbody>
{%- for t in site.data.techniques -%}{%- if t.cross contains "**On CNNs:**" or t.cross contains "**Works on both" or t.cross contains "**Between both" %}
<tr><td><a href="{{ t.ch }}.html#t-{{ t.id }}">{{ t.name }}</a></td><td>{{ t.design }}</td><td>{% assign x = t.cross | remove: "**On CNNs:** " %}{% assign x0 = x | slice: 0 | upcase %}{{ x | slice: 1, 2000 | prepend: x0 | markdownify | remove: "<p>" | remove: "</p>" | strip }}</td></tr>
{%- endif -%}{%- endfor %}
</tbody>
</table>
</div>

## CNN → LLM: the family tree

| CNN method | What had to change | LLM method |
|---|---|---|
| Optimal Brain Surgeon (1993), OBQ (2022) | one fixed order, one shared factorisation | GPTQ, SparseGPT |
| Cross-layer equalization (2019) | choose scales from activations, move them through LayerNorm | SmoothQuant, AWQ |
| AdaRound (2020) | signed gradients, 200 steps per block | AutoRound |
| BRECQ (2021) | block = decoder layer; training only scales at the end | OmniQuant, EfficientQAT |
| LSQ (2020) | learn scales only, or per small block | QAD with learned scales |
| ZeroQ (2020) | the model writes its own calibration data | LLM-QAT |
| Product quantization (2020) | additive codebooks, lattices | AQLM, QuIP# |
| XNOR-Net (2016) | ternary weights, 8-bit activations, trained from scratch | BitNet b1.58 |
| Channel pruning (2016–17) | prune heads, neurons, embedding width; recover by distillation | LLM-Pruner, Minitron |
| BranchyNet (2016) | exit per token, then verify | LayerSkip |
| Slimmable networks (2019) | nested feed-forward widths | MatFormer |

And the notes from the catalogue, for every CNN-born technique:

<div class="table-wrap" markdown="0">
<table>
<thead><tr><th>Technique</th><th>Designed for</th><th>On LLMs</th></tr></thead>
<tbody>
{%- for t in site.data.techniques -%}{%- if t.cross contains "**On LLMs:**" %}
<tr><td><a href="{{ t.ch }}.html#t-{{ t.id }}">{{ t.name }}</a></td><td>{{ t.design }}</td><td>{% assign x = t.cross | remove: "**On LLMs:** " %}{% assign x0 = x | slice: 0 | upcase %}{{ x | slice: 1, 2000 | prepend: x0 | markdownify | remove: "<p>" | remove: "</p>" | strip }}</td></tr>
{%- endif -%}{%- endfor %}
</tbody>
</table>
</div>

## What does not cross

- **BatchNorm tricks to LLMs.** Folding, re-estimation, DFQ and ZeroQ all read stored statistics that LayerNorm does not have.
- **KV-cache methods to CNNs.** There is no cache. Streaming audio CNNs keep small state buffers, which you can quantize like any activation.
- **Runtime formats.** GGUF and EXL are containers for LLM runtimes.
- **Per-token dynamic scales to NPUs.** The method is fine; the silicon expects fixed scales.
- **Winograd to LLMs.** It exploits the overlap of sliding windows, and a matrix product has none.

## A procedure for each direction

**You have a CNN and an LLM toolbox**

1. Look at the normalisation. BatchNorm and ReLU: continue here. LayerNorm and GELU (ViT, ConvNeXt, Swin): treat it like a small LLM and use SmoothQuant at W8A8 or rotations at W4A4.
2. Fold BatchNorm, then set W8A8 with per-channel weights and bias correction. Measure.
3. Need smaller weights, and the NPU has INT4 weights? Unfold and run GPTQ at W4A8. Keep the first, last and depthwise layers at 8 bits.
4. Still short? Use QAT with a KL loss to the original network, on unlabelled images from your own camera.
5. Need fewer operations? Prune channels with DepGraph and distil. Do that *before* steps 2 to 4.

**You have an LLM and a CNN background**

1. Replace “BatchNorm folding and bias correction” with “find the outlier channels”.
2. Replace per-tensor static activation scales with per-token dynamic ones, or a block-scaled format.
3. Use W4A16 if decoding is limited by memory, and FP8 or NVFP4 if it is limited by compute.
4. Replace QAT on labels with QAD on the model’s own outputs.

<div class="callout ponder"><span class="ct">Open question</span>
<p>GPTQ on a depthwise layer has nine weights and nine inputs, so its Hessian can barely help. The next pointwise layer sees all of those errors and has hundreds of weights. Could you quantize the depthwise layer first and let the pointwise layer absorb the error, as GPTAQ does across layers? How far would that close the MobileNet gap?</p>
</div>

## Key Takeaways

- Unfold turns a convolution into a linear layer; from there, GPTQ, AWQ, Wanda and SparseGPT need no change.
- GPTQ is worth bringing to CNNs, most of all below 4 bits. SparseGPT is too, if you cannot retrain. Bias correction is worth keeping, and it is free.
- AWQ, SmoothQuant and rotations treat activation outliers. BatchNorm CNNs have few, and plain static ranges did as well or better there; ViTs and ConvNeXt have them.
- “GPTQ for CNNs” can mean two different algorithms. Ask whether it uses a Hessian or gradient steps.
- Most LLM methods have a CNN ancestor, so experience with one family is a head start in the other.

## Check Yourself

<details class="check"><summary>Why does AWQ help a 7 B language model much more than a ResNet?</summary>
<p>AWQ scales up weights that multiply unusually large activation channels, so their rounding error shrinks relative to the signal. LLM activations have such channels. In a ResNet, BatchNorm gives every channel a similar scale, so there is no channel that deserves special protection.</p></details>
<details class="check"><summary>You quantize a CNN’s weights to 4 bits and top-1 falls from 77 % to 10 %. What do you try first, and why?</summary>
<p>Bias correction. Post-ReLU inputs have a positive mean, so rounding and clipping errors shift each output channel’s mean, and the shifts add up through the layers. Subtracting them needs one forward pass and no training. In our runs it recovered most of the loss.</p></details>
<details class="check"><summary>A colleague wants W4A16 on a phone CNN because it worked for their chatbot. What would you ask?</summary>
<p>What limits the CNN. W4A16 reduces weight traffic, which dominates LLM decoding but rarely a CNN, where each weight is reused at thousands of positions. If the goal is download size it is fine. For speed, check whether the NPU accelerates W4A8, and otherwise use W8A8 or fewer channels.</p></details>
<details class="check"><summary>Why must the four weights of a 2:4 group in a convolution run along input channels?</summary>
<p>Sparse tensor cores use the index of each kept weight to select the matching input value within a dot product. The dot product runs over input channels, so that is the direction in which weights can be skipped.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Optimal Brain Compression (OBQ) | Frantar & Alistarh, NeurIPS 2022 | [arXiv:2208.11580](https://arxiv.org/abs/2208.11580) | The CNN ancestor of GPTQ and SparseGPT |
| GPTQ | Frantar et al., ICLR 2023 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | The method tested here |
| Data-Free Quantization | Nagel et al., ICCV 2019 | [arXiv:1906.04721](https://arxiv.org/abs/1906.04721) | Equalization and bias correction |
| AWQ | Lin et al., MLSys 2024 | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) | Activation-aware scaling |
| SmoothQuant | Xiao et al., ICML 2023 | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) | Moving outliers into weights |
| QuaRot | Ashkboos et al., 2024 | [arXiv:2404.00456](https://arxiv.org/abs/2404.00456) | Hadamard rotations |
| SparseGPT | Frantar & Alistarh, 2023 | [arXiv:2301.00774](https://arxiv.org/abs/2301.00774) | One-shot pruning |
| Wanda | Sun et al., 2023 | [arXiv:2306.11695](https://arxiv.org/abs/2306.11695) | Activation-aware pruning |
| Gradient-Based Post-Training Quantization: Challenging the Status Quo | 2023 | [arXiv:2308.07662](https://arxiv.org/abs/2308.07662) | The other “GPTQ” |
| Model Compression Toolkit: GPTQ | Sony | [docs](https://sony.github.io/model_optimization/model_compression_toolkit/gptq/) | Gradient-based PTQ for CNNs |
| Why Sub-4-Bit Vision CNNs Collapse | 2026 | [arXiv:2611.23445](https://arxiv.org/abs/2611.23445) | Failures in late pointwise and depthwise layers |
| Imagenette | fast.ai | [github](https://github.com/fastai/imagenette) | The test images |

---

**Next:** [Chapter 24 — The CNN Playbook](24_cnn_playbook.md): from a trained vision network to a shipped one, step by step.

[← Back to Contents](./README.md)
