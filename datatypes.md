---
title: "The Datatype Map"
description: "Which datatype each model-optimization technique was designed for, where else it is used, and which hardware multiplies it natively: W8A8, FP8, W4A16, W4A8, W4A4, NVFP4, 3-bit and below. GPTQ is W4A16, SmoothQuant is W8A8, QuaRot is W4A4."
wide: true
---

[← Back to Contents](./README.md)

# The Datatype Map

<p class="hh-dek">A technique’s headline result was measured on one datatype. GPTQ was designed for W4A16, SmoothQuant for W8A8, QuaRot for W4A4. Most stretch further, but the further you go from the design point, the less the published numbers tell you. This page maps all {{ site.data.techniques | size }} techniques to their datatypes, and datatypes to chips.</p>

<div id="dtmap" class="wide"><noscript>The map needs JavaScript. Each technique’s datatype is also on its spec card and in assets/data/techniques.json (fields designed_for, also_used_with, datatypes).</noscript></div>

## How to read WxAy

**W** is the bit-width of the stored weights and **A** the bit-width of the activations they are multiplied with. The multiplier runs at the wider of the two.

| Label | Stored weights | Multiplication | What it saves | Typical use |
|---|---|---|---|---|
| W8A8 (INT8) | INT8 | INT8 | memory, traffic, math and energy | CNNs on NPUs and CPUs, ViTs, LLMs on older GPUs |
| W8A8 (FP8) | E4M3 | FP8 | the same, with less trouble from outliers | LLM serving on Hopper and Blackwell |
| W4A16 | INT4, NF4, codebooks | FP16 or BF16 | memory and weight traffic, *not* math | LLMs with few users at once |
| W4A8 | INT4 | INT8 | memory, traffic, and INT8 math | LLMs on CPUs and phones, CNNs on newer NPUs |
| W4A4 (INT4) | INT4 | INT4 | everything; needs INT4 multipliers | FPGAs, ASICs, some NPUs |
| W4A4 (NVFP4, MXFP4) | E2M1 with block scales | FP4 | everything, natively on Blackwell | LLM and diffusion serving |
| W3 and W2 | integers or codebooks | FP16 | memory only; decoding costs time | very large models on small GPUs |
| W1.58, W1 | ternary, binary | additions, or XNOR | multiplications disappear | models trained that way |

A16 is also written A32 in older CNN papers: activations are simply left alone.

## Does your chip multiply it natively?

● native multiplication · ○ accepted, but expanded to a wider type before the multiplier · – not useful

| Hardware (December 2026) | W8A8 INT8 | FP8 | W4A16 | W4A8 | W4A4 INT4 | W4A4 FP4 | ≤ 3 bits |
|---|---|---|---|---|---|---|---|
| NVIDIA Hopper (H100, H200) | ● | ● | ○ | ○ | ○ | ○ | ○ |
| NVIDIA Blackwell (B200, B300, RTX 50) | ● | ● | ○ | ○ | ○ | ● | ○ |
| AMD MI350 series | ● | ● | ○ | ○ | ○ | ● (MXFP4) | ○ |
| x86 with VNNI or AMX | ● | – | ○ | ○ | ○ | – | ○ |
| Phone NPUs | ● | – | varies | ○ or ● | few | – | – |
| Microcontrollers | ● | – | – | ○ | – | – | rare |
| FPGA | ● | possible | possible | ● | ● | possible | ● |

“Accepted” still saves memory and traffic. It is a good deal when memory is your limit and no gain at all when math is. [Chapter 1](01_landscape.md) shows how to tell, and [Chapter 2](02_number_formats.md) explains the formats.

## Using a method away from its design point

Four checks before you trust GPTQ at W3A4 because it was good at W4A16:

1. **Weight-only methods say nothing about activations.** GPTQ, AWQ and HQQ choose weights. For W4A8 or W4A4 you must add an activation method: static calibration, SmoothQuant, rotations or block scales.
2. **Granularity comes with the datatype.** W4A16 results usually assume one scale per 32 or 128 weights. An NPU gives you one per channel, which is a harder problem.
3. **The grid matters.** A rounding method can target any grid (GPTQ works for FP4 and GGUF types too), but its scale search has to be changed to match.
4. **Below 3 bits is a different field.** Expect codebooks after training ([Chapter 7](07_llm_weight_only.md)) or training with the quantizer in the loop ([Chapter 10](10_qat.md)).

## The full list

<div class="table-wrap" markdown="0">
<table>
<thead><tr><th>Technique</th><th>Designed for</th><th>Also used with</th></tr></thead>
<tbody>
{%- for f in site.data.families -%}{%- for t in site.data.techniques -%}{%- if t.fam == f.id %}
<tr><td><a href="{{ t.ch }}.html#t-{{ t.id }}">{{ t.name }}</a></td><td>{{ t.design }}</td><td>{{ t.also | default: "–" }}</td></tr>
{%- endif -%}{%- endfor -%}{%- endfor %}
</tbody>
</table>
</div>

[← Back to Contents](./README.md)
