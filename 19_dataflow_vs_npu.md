---
title: "Dataflow vs NPU Processing"
description: "Two ways to build an accelerator and what each means for optimization: time-multiplexed NPU overlays (systolic arrays, stationarity, tiling, double buffering, utilization losses) vs spatial dataflow (one engine per layer, streaming FIFOs, folding with PE×SIMD, multi-threshold streamlining), FPGAs, wafer-scale and SRAM-only LLM chips — with a folding optimizer and a scheduler lab."
techniques: [dataflow, npusched]
related:
  - { id: langmod-asic, why: "TPUs, Trainium, Groq, Cerebras and other accelerators from the LLM side." }
  - { id: chips, why: "Memory hierarchies, interconnects and how accelerators are built." }
  - { id: inference, why: "Serving on heterogeneous hardware." }
---

[← Back to Contents](./README.md)

# Dataflow vs NPU Processing

> **The one-sentence version:** An NPU builds one powerful compute array and runs the network through it layer after layer, fetching weights and spilling activations as it goes; a dataflow machine builds a pipeline with a dedicated engine for every layer and streams activations between them with weights held on chip — and the two reward almost opposite optimization strategies.

Most of this atlas assumes, without saying so, a **time-multiplexed** machine: a GPU or NPU that executes one operator at a time on shared compute, with weights in DRAM. A second family of accelerators works differently. In a **spatial dataflow** design every layer gets its own hardware, activations flow from layer to layer without returning to memory, and the question is not “how fast is one matmul” but “how balanced is the pipeline”. FPGA flows such as FINN and hls4ml are built this way; wafer-scale and SRAM-only LLM chips borrow heavily from it. Optimizing for one looks very different from optimizing for the other.

<figure class="plate">
<div class="fig" data-fig="archs"><noscript>Left: an NPU overlay — one PE array and SRAM tiles, with weights and spilled activations in DRAM, running layer 1 then layer 2. Right: spatial dataflow — one engine per layer, sized by its work, connected by FIFOs, with weights stored next to each engine.</noscript></div>
<figcaption>Time-multiplexed overlay (left) versus spatial dataflow (right). The overlay reuses one array for every layer; the dataflow design spends area on every layer at once and streams between them.</figcaption>
</figure>

| | NPU / overlay (time-multiplexed) | Spatial dataflow |
|---|---|---|
| Compute | one large array (systolic / vector), reused by every layer | one engine per layer (or per group of layers), sized by its work |
| Control | instruction stream or command lists from a compiler | static wiring / configuration; data arrival triggers compute |
| Weights | DRAM, tiled into SRAM layer by layer | resident on chip next to their engine |
| Activations | written to SRAM/DRAM between layers | streamed through FIFOs, line buffers |
| Throughput | 1 / Σ layer times (layers serialised per input) | 1 / slowest stage (layers overlap across inputs) |
| Latency | Σ layer times | ≈ pipeline fill + one stage time |
| Model switching | instant — load new weights and program | slow — reconfigure or recompile (FPGAs: new bitstream) |
| Precision | the array’s native formats (INT8, FP8, …) | any width per layer (FPGAs), often 1–8 bits |
| Limits | memory bandwidth for weights and spills | on-chip capacity for weights; balance between stages |
| Examples | Edge TPU, Hexagon NPU, Ethos-U, NVDLA, TPU cores, most phone/auto NPUs, GPUs | FINN, hls4ml, Vitis-style dataflow designs; elements of Cerebras, Groq, SambaNova, Tenstorrent |

## Inside an NPU: systolic arrays and stationarity

Most NPUs centre on a **systolic array**: a grid of multiply-accumulate units through which operands flow rhythmically between neighbours, so each value fetched from SRAM is reused across a whole row or column of MACs. Which operand stays still defines the **dataflow** of the array itself (Eyeriss’ taxonomy):

- **Weight-stationary** — weights preloaded into the PEs, activations stream across, partial sums flow down (TPU v1, many edge NPUs). Weight reuse is maximal; good when the same weights see many activations.
- **Output-stationary** — each PE accumulates one output; weights and activations both stream. Partial sums never move.
- **Row-stationary** (Eyeriss) — maps 1-D convolution rows to PEs to maximise reuse of all three operands for convolutions.

<figure class="plate">
<div class="fig" data-fig="systolic"><noscript>A 4×4 weight-stationary systolic array: weights w_ij preloaded, activations x_r flowing in from the left, partial sums y_q flowing out of the bottom.</noscript></div>
<figcaption>A weight-stationary systolic array. Layers larger than the array are split into tiles that are loaded one after another — the time-multiplexing that defines an overlay.</figcaption>
</figure>

An array is only as good as its **mapping**. A weight-stationary $R\times C$ array maps the reduction dimension ($C_\text{in}\cdot k^2$ for a conv) onto rows and output channels onto columns; any layer whose dimensions are not multiples of the array leaves PEs idle — and some layer types barely use it at all:

```python
import math
R = C = 128                                         # a 128x128 weight-stationary array
def utilisation(K, N):                              # reduction dim K -> rows, output channels N -> columns
    tiles = math.ceil(K / R) * math.ceil(N / C)
    return K * N / (tiles * R * C)
layers = {
    "3x3 conv, 256->256": (256 * 9, 256),
    "1x1 conv, 96->576 (MobileNet expand)": (96, 576),
    "3x3 depthwise, 576 ch (each channel alone)": (9, 1),
    "FC 4096->4096": (4096, 4096),
    "first conv, 3->32, 3x3": (27, 32),
}
for name, (K, N) in layers.items():
    print(f"{name:44s} PE utilisation {utilisation(K, N):6.1%}")
```

```text
3x3 conv, 256->256                           PE utilisation 100.0%
1x1 conv, 96->576 (MobileNet expand)         PE utilisation  67.5%
3x3 depthwise, 576 ch (each channel alone)   PE utilisation   0.1%
FC 4096->4096                                PE utilisation 100.0%
first conv, 3->32, 3x3                       PE utilisation   5.3%
```

That last pair of rows is why depthwise-separable networks (Chapter 16) are “FLOP-efficient but not latency-efficient” on many NPUs, and why NPU vendors add dedicated depthwise units or vector engines next to the array.

## NPU tiling and scheduling

{% include spec.html id="npusched" %}

An NPU compiler’s job, per layer: split the computation into tiles that fit on-chip SRAM, choose which operand stays resident, order the tiles to maximise reuse, **double-buffer** so the DMA engine loads tile $i+1$ while the array computes tile $i$, and **fuse** consecutive layers when the intermediate fits on chip so it never goes to DRAM (Chapter 18). The result is a per-layer roofline: each layer is compute-bound (array busy) or memory-bound (waiting on DMA), and the total latency is the sum.

<figure class="algo" data-intro="What an NPU compiler does for every layer of the graph. The quality of these decisions decides whether the NPU runs at 10 % or 80 % of its peak.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">NPU layer scheduling (overlay)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>layer (weights W, input A), array R × C, SRAM S, DMA bandwidth BW</div>
<ol class="algo-lines">
<li data-note="Pick tile sizes for weights, inputs and outputs so that two copies of each (double buffering) fit in SRAM.">choose tiles (t_W, t_A, t_O) with 2·(t_W + t_A) + t_O ≤ S</li>
<li data-note="Pick the stationary operand: keep weights resident if they are reused across many activation tiles (convs, large batch); keep activations if the layer has few weights but large inputs.">choose loop order / stationary operand to maximise reuse</li>
<li data-note="Prefetch the next tile while computing this one.">for each tile i:  DMA(tile i+1) ∥ compute(tile i) <i>▷ double buffering</i></li>
<li data-note="If the output tile is consumed by the next layer and fits on chip, keep it — fuse the layers and skip a DRAM round trip.">if next layer can consume on chip: fuse ; else write output to DRAM</li>
<li data-note="The layer time is the max of compute and DMA time (plus pipeline bubbles); the network time is the sum over layers.">t_layer ≈ max(MACs / (R·C·util), bytes / BW)</li>
</ol>
<div class="algo-sig"><b>out</b>a command stream: DMA descriptors, array instructions and synchronisation for every tile</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

**What to optimize for an NPU:** quantize to the array’s native formats (and match its scale granularity — often per-tensor activations); prune *structurally* (channels, not scattered weights); make layers multiples of the array dimensions; avoid unsupported ops (the fallback cliff, Chapter 18); shrink weights and activations so tiles fit and layers fuse; prefer regular convs over depthwise if the NPU has no depthwise engine. Batch helps throughput by reusing each fetched weight tile across more inputs.

<details class="walk" id="walk-npusched" data-walk="net/npusched"><summary>NPU scheduling: tile the layer to fit the local memory</summary></details>

## Spatial dataflow: one engine per layer

{% include spec.html id="dataflow" %}

FINN (Umuroglu et al., 2017) and its successors compile a quantized network into a **streaming pipeline**: every layer becomes a hardware block (a matrix–vector–activation unit, a sliding-window unit for convolutions, a pooling unit), connected by FIFOs. Weights are stored in on-chip memory (BRAM, URAM or LUTs) inside the block that uses them. A new image can enter the pipeline as soon as the first layer is free, so all layers work simultaneously on different inputs (or different rows of the same input).

The key design parameter is **folding**. A fully parallel layer would compute every MAC every cycle — far too much hardware. Each matrix–vector unit instead has **PE** processing elements (output channels computed in parallel) each with **SIMD** lanes (inputs consumed in parallel), and takes

$$\text{cycles}_\ell = \frac{\text{MH}_\ell}{\text{PE}_\ell}\cdot\frac{\text{MW}_\ell}{\text{SIMD}_\ell}\cdot\text{(output pixels)}_\ell$$

for an $\text{MH}\times\text{MW}$ weight matrix. Throughput is set by the slowest layer — the **initiation interval** $\text{II} = \max_\ell \text{cycles}_\ell$ — so the design goal is to *balance* the stages: give each layer parallelism proportional to its work, until the resource budget runs out.

<figure class="algo" data-fig="fold" data-intro="Folding a streaming dataflow design. Resources (LUTs, DSPs) scale with PE × SIMD × bit-widths; throughput with the slowest stage.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Balancing a dataflow pipeline by folding</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>layers ℓ with MACs per input M_ℓ, weight/activation bits, resource budget B, cost per MAC lane c(w, a)</div>
<ol class="algo-lines">
<li data-s="0" data-note="Start fully folded: one lane per layer — tiny, slow.">PE_ℓ ← 1 ;  SIMD_ℓ ← 1 for all ℓ</li>
<li data-s="1" data-note="The pipeline runs at the speed of its slowest stage.">repeat:  ℓ* ← argmax_ℓ cycles_ℓ <i>▷ the bottleneck</i></li>
<li class="i1" data-s="1" data-note="Unfold the bottleneck: increase SIMD (or PE) to the next divisor of its matrix dimensions — parallelism must divide the work evenly.">raise SIMD_ℓ* or PE_ℓ* to the next divisor</li>
<li class="i1" data-s="1" data-note="Lane cost grows with operand widths — narrower bits buy more lanes for the same budget.">if Σ_ℓ PE_ℓ·SIMD_ℓ·c(w_ℓ, a_ℓ) > B: undo and stop</li>
<li data-s="1" data-note="Result: stage times as equal as the budget allows. Throughput = clock / II.">II ← max_ℓ cycles_ℓ ;  throughput ← f_clk / II</li>
</ol>
<div class="algo-sig"><b>out</b>per-layer PE/SIMD — a balanced pipeline</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
# A FINN-style folding optimiser for a small CNN on an FPGA-like budget.
layers = [  # name, MH (out ch), MW (in ch * k * k), output pixels, weight bits, act bits
    ("conv1", 64, 3 * 9, 32 * 32, 4, 4), ("conv2", 64, 64 * 9, 32 * 32, 4, 4), ("conv3", 128, 64 * 9, 16 * 16, 4, 4),
    ("conv4", 128, 128 * 9, 16 * 16, 4, 4), ("conv5", 256, 128 * 9, 8 * 8, 4, 4), ("fc", 10, 256 * 16, 1, 4, 4)]
divisors = lambda n: [d for d in range(1, n + 1) if n % d == 0]
lane_cost = lambda w, a: w * a                                     # LUTs per MAC lane ~ w*a for small widths

def fold(budget, bits=None):
    cfg = {}
    for name, MH, MW, px, w, a in layers:
        w, a = bits or (w, a); cfg[name] = dict(MH=MH, MW=MW, px=px, w=w, a=a, pe=1, simd=1)
    cycles = lambda c: (c["MH"] // c["pe"]) * (c["MW"] // c["simd"]) * c["px"]
    cost = lambda: sum(c["pe"] * c["simd"] * lane_cost(c["w"], c["a"]) for c in cfg.values())
    while True:
        name = max(cfg, key=lambda n: cycles(cfg[n])); c = cfg[name]
        nxt_simd = [d for d in divisors(c["MW"]) if d > c["simd"]]
        nxt_pe = [d for d in divisors(c["MH"]) if d > c["pe"]]
        if nxt_simd: c["simd"] = nxt_simd[0]
        elif nxt_pe: c["pe"] = nxt_pe[0]
        else: break
        if cost() > budget:
            if nxt_simd: c["simd"] = [d for d in divisors(c["MW"]) if d < nxt_simd[0]][-1]
            else: c["pe"] = [d for d in divisors(c["MH"]) if d < nxt_pe[0]][-1]
            break
    ii = max(cycles(c) for c in cfg.values())
    return ii, cost(), {n: (c["pe"], c["simd"], cycles(c)) for n, c in cfg.items()}

f_clk = 200e6
for label, bits in [("W4A4", None), ("W8A8", (8, 8)), ("W2A2", (2, 2))]:
    ii, used, cfg = fold(budget=60_000, bits=bits)
    print(f"{label}: II = {ii:7d} cycles -> {f_clk / ii:8.0f} frames/s at 200 MHz (budget used {used:,})")
ii, used, cfg = fold(budget=60_000)
for n, (pe, simd, cyc) in cfg.items(): print(f"   {n:5s} PE={pe:3d} SIMD={simd:3d} cycles={cyc:6d}")
```

```text
W4A4: II =   32768 cycles ->     6104 frames/s at 200 MHz (budget used 57,056)
W8A8: II =  131072 cycles ->     1526 frames/s at 200 MHz (budget used 57,088)
W2A2: II =    8192 cycles ->    24414 frames/s at 200 MHz (budget used 57,056)
   conv1 PE=  4 SIMD= 27 cycles= 16384
   conv2 PE=  2 SIMD=576 cycles= 32768
   conv3 PE=  1 SIMD=576 cycles= 32768
   conv4 PE=  1 SIMD=1152 cycles= 32768
   conv5 PE=  1 SIMD=576 cycles= 32768
   fc    PE=  1 SIMD=  2 cycles= 20480
```

The same budget buys roughly four times the throughput at W2A2 as at W4A4, and four times W8A8 again — arbitrary low bit-widths (Chapter 5) are a *compute* optimization on a dataflow fabric. And the balanced configuration shows the stage cycles nearly equal: an unbalanced pipeline wastes every engine that waits for the bottleneck.

<details class="walk" id="walk-dataflow" data-walk="net/dataflow"><summary>Spatial dataflow: every layer gets its own engine</summary></details>

### Streamlining: thresholds instead of arithmetic

FINN removes floating point from the pipeline with **streamlining** (Umuroglu & Jahre, 2017): scale factors, BatchNorm and the activation quantizer that follow an integer matmul are all monotonic, so “compute the integer accumulator, apply BN, quantize to $n$ bits” collapses into **comparing the accumulator with $2^n - 1$ integer thresholds** and counting how many it exceeds. No multipliers, no floats — just comparators, which LUTs implement cheaply.

```python
import numpy as np
rng = np.random.default_rng(0)
acc = rng.integers(-3000, 3000, 100_000)                     # integer accumulators of one output channel
gamma, beta, mu, var, s_in = 1.7, 0.3, 120.0, 9e5, 0.004     # BN params, input scale of the accumulator
bits, s_out = 2, 0.5                                         # 2-bit unsigned output activation (quantized ReLU), step 0.5

def reference(a):                                            # float path: dequant -> BN -> ReLU-quantize
    x = gamma * (a * s_in - mu * s_in) / np.sqrt(var * s_in ** 2) + beta
    return np.clip(np.round(x / s_out), 0, 2 ** bits - 1).astype(int)

# streamlined path: find the integer thresholds once, then count crossings
levels = np.arange(1, 2 ** bits)                             # output steps 1..3
x_at = (levels - 0.5) * s_out                                # BN-output value where rounding switches up
thresholds = np.ceil(((x_at - beta) * np.sqrt(var * s_in ** 2) / gamma + mu * s_in) / s_in).astype(int)
streamlined = (acc[:, None] >= thresholds[None, :]).sum(1)
print("integer thresholds:", thresholds.tolist())
print("identical outputs:", np.array_equal(streamlined, reference(acc)))
```

```text
integer thresholds: [93, 372, 651]
identical outputs: True
```

**What to optimize for dataflow:** make the *whole model fit on chip* (weights at low and per-layer bit-widths, pruning that removes whole channels or reduces folding cost); quantize every layer as low as accuracy allows, because lanes are cheaper at low bits; prefer **plain, branch-free** architectures (RepVGG-style, Chapter 16) that map to a straight pipeline; balance layer work so no stage dominates; use QAT (Brevitas) to reach 1–4 bits. Batch is irrelevant — the pipeline is already full at batch 1, which is why dataflow designs win on latency.

## Dataflow at datacenter scale

The same ideas, at much larger scale, define several non-GPU AI systems (details as published by the vendors, December 2026):

- **Cerebras WSE-3** — one wafer-scale chip with about 900 000 cores and 44 GB of on-chip SRAM; models that fit run with weights resident and layers mapped spatially across the wafer; larger models use a weight-streaming mode from external memory.
- **Groq LPU** — about 230 MB of SRAM per chip, no HBM, deterministic compiler-scheduled execution; large models are partitioned across hundreds of chips, each holding a slice of the layers, in a pipeline.
- **SambaNova RDU** — a reconfigurable dataflow unit with a three-tier memory system (on-chip SRAM, HBM, DDR), built for many models served by one system.
- **Tenstorrent** — a mesh of cores with explicit data movement between them, programmable to run layers spatially across the grid.
- **Graphcore IPU** — about 900 MB of in-processor memory per chip in bulk-synchronous execution.

```python
# How many SRAM-only chips does a model need to keep every weight on chip?
sram_gb = {"one WSE-3 (44 GB)": 44.0, "Groq LPU (0.23 GB/chip)": 0.23, "IPU (0.9 GB/chip)": 0.9}
for params_b in (8, 70):
    for bits in (16, 8, 4):
        gb = params_b * bits / 8
        need = " | ".join(f"{k}: {('fits' if gb <= v else f'{-(-gb // v):.0f} wafers') if 'WSE' in k else f'{-(-gb // v):.0f} chips'}" for k, v in sram_gb.items())
        print(f"{params_b:2d} B params at {bits:2d} bits = {gb:5.1f} GB of weights -> {need}")
```

```text
 8 B params at 16 bits =  16.0 GB of weights -> one WSE-3 (44 GB): fits | Groq LPU (0.23 GB/chip): 70 chips | IPU (0.9 GB/chip): 18 chips
 8 B params at  8 bits =   8.0 GB of weights -> one WSE-3 (44 GB): fits | Groq LPU (0.23 GB/chip): 35 chips | IPU (0.9 GB/chip): 9 chips
 8 B params at  4 bits =   4.0 GB of weights -> one WSE-3 (44 GB): fits | Groq LPU (0.23 GB/chip): 18 chips | IPU (0.9 GB/chip): 5 chips
70 B params at 16 bits = 140.0 GB of weights -> one WSE-3 (44 GB): 4 wafers | Groq LPU (0.23 GB/chip): 609 chips | IPU (0.9 GB/chip): 156 chips
70 B params at  8 bits =  70.0 GB of weights -> one WSE-3 (44 GB): 2 wafers | Groq LPU (0.23 GB/chip): 305 chips | IPU (0.9 GB/chip): 78 chips
70 B params at  4 bits =  35.0 GB of weights -> one WSE-3 (44 GB): fits | Groq LPU (0.23 GB/chip): 153 chips | IPU (0.9 GB/chip): 39 chips
```

On SRAM-only machines, **quantization is capacity**: halving bits halves the number of chips (or keeps a model on one wafer), which matters far more than any speed-up in the arithmetic. That is the opposite of the batch-1 GPU view (bits as bandwidth) and the large-batch GPU view (bits as math throughput) of Chapter 1.

## Side by side

<div class="lab" data-lab="dataflow" id="lab-dataflow"><noscript>Interactive lab: the same CNN, MobileNet-like or tiny transformer mapped onto a time-multiplexed NPU and onto a spatial dataflow pipeline, with MAC budget, SRAM, DRAM bandwidth and weight/activation bit-widths; shows latency, throughput, whether weights fit, and Gantt charts of both schedules.</noscript></div>

| Optimization | On an NPU overlay | On spatial dataflow |
|---|---|---|
| Lower bit-width | memory (fewer bytes per tile) and math only in native formats | more lanes per area at *any* width — throughput ∝ 1/(w·a) roughly |
| Mixed precision | limited to the formats the array has | free per layer; allocate by sensitivity under a LUT budget |
| Unstructured sparsity | rarely helps (dense arrays) | can remove LUTs/weights entirely (pruned weights need no hardware) |
| Channel pruning | smaller tiles, fewer passes | smaller engines, more budget for others |
| Model must fit on chip | no (tiles stream from DRAM) | yes — or the design must stream weights and loses its edge |
| Batch size | higher batch → better weight reuse | irrelevant; batch 1 already fills the pipeline |
| Depthwise / branchy nets | poor array utilisation | fine, if each layer’s engine is sized for it; branches cost buffers |
| Switching models | cheap | expensive (recompile / reconfigure) |

**Choose an NPU overlay** when many models share the device, models change often, they do not fit on chip, or the vendor toolchain is what you have. **Choose dataflow** when one model runs continuously at the lowest possible latency, it can be made to fit on chip (often thanks to aggressive low-bit QAT), and you control the hardware mapping — trigger systems, high-frame-rate vision, network packet inspection, and increasingly LLM serving on SRAM-rich systems.

<div class="callout ponder"><span class="ct">Open question</span>
<p>GPUs are moving toward dataflow (larger SRAM, thread-block clusters, distributed shared memory, warp-specialised producer/consumer kernels), and dataflow chips toward programmability. If the two converge, which of today’s optimizations survive — the ones that cut bytes, the ones that cut MACs, or the ones that balance stages?</p>
</div>

## Key Takeaways

- NPUs time-multiplex one array over all layers; dataflow designs build a pipeline with one engine per layer.
- NPU performance hinges on mapping and tiling: utilisation losses for small or depthwise layers, double buffering, layer fusion, and the per-layer roofline.
- Dataflow throughput is clock ÷ slowest stage; folding (PE × SIMD) balances stages under a resource budget.
- On LUT fabrics, MAC lanes cost roughly w·a, so lower and per-layer bit-widths directly buy throughput; streamlining turns BN + quantize into integer thresholds.
- On SRAM-only and wafer-scale systems, bits are capacity: fewer bits means fewer chips.
- The same optimization can be decisive on one architecture and irrelevant on the other — know which machine you are optimizing for.

## Check Yourself

<details class="check"><summary>Why does a 3×3 depthwise convolution use a weight-stationary 128×128 array so poorly?</summary>
<p>Each output channel depends on only its own input channel: the reduction dimension is 9 (3×3) and there is no cross-channel sum to spread across rows, so at most 9 of 128 rows are busy per channel — under 1 % utilisation without a dedicated depthwise engine.</p></details>
<details class="check"><summary>A dataflow layer has a 128 × 576 weight matrix and 256 output pixels. With PE = 16 and SIMD = 32, how many cycles per frame?</summary>
<p>(128/16) × (576/32) × 256 = 8 × 18 × 256 = 36 864 cycles.</p></details>
<details class="check"><summary>Why does a dataflow pipeline not benefit from batching, while an NPU does?</summary>
<p>The pipeline already keeps every engine busy with successive inputs (or rows) at batch 1; batching adds nothing. An NPU benefits because each weight tile fetched from DRAM can be reused across all inputs in the batch, raising arithmetic intensity.</p></details>
<details class="check"><summary>How can BatchNorm followed by a 2-bit quantized ReLU be implemented without multipliers?</summary>
<p>The composition is a monotonic step function of the integer accumulator, so it equals the number of precomputed integer thresholds (3 for 2 bits) that the accumulator meets or exceeds — comparisons only (FINN’s streamlining).</p></details>
<details class="check"><summary>On an SRAM-only multi-chip system, why can 4-bit quantization matter more than on a GPU at batch 1?</summary>
<p>Weights must reside on chip, so bits set how many chips the model occupies (capacity and cost), not just how fast weights stream. Halving bits halves the chip count; on a GPU it “only” roughly doubles batch-1 decode speed.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| FINN: A Framework for Fast, Scalable Binarized Neural Network Inference | Umuroglu et al., FPGA 2017 | [arXiv:1612.07119](https://arxiv.org/abs/1612.07119) | Streaming dataflow, folding |
| FINN-R | Blott et al., TRETS 2018 | [arXiv:1809.04570](https://arxiv.org/abs/1809.04570) | Arbitrary-precision dataflow flow |
| Streamlined Deployment for Quantized Neural Networks | Umuroglu & Jahre, 2017 | [arXiv:1709.04060](https://arxiv.org/abs/1709.04060) | Streamlining into thresholds |
| hls4ml | Duarte et al., JINST 2018 | [arXiv:1804.06913](https://arxiv.org/abs/1804.06913) | Dataflow inference for physics triggers |
| Eyeriss | Chen et al., ISCA 2016 | [doi](https://doi.org/10.1109/ISCA.2016.40) | Row-stationary dataflow, taxonomy |
| In-Datacenter Performance Analysis of a Tensor Processing Unit | Jouppi et al., ISCA 2017 | [arXiv:1704.04760](https://arxiv.org/abs/1704.04760) | Weight-stationary systolic NPU |
| Timeloop | Parashar et al., ISPASS 2019 | [doi](https://doi.org/10.1109/ISPASS.2019.00042) | Mapping-space exploration |
| Benchmarking Quantized Neural Networks on FPGAs with FINN | Ducasse et al., 2021 | [arXiv:2102.01341](https://arxiv.org/abs/2102.01341) | FINN folding and resources |
| Brevitas | AMD Research | [github](https://github.com/Xilinx/brevitas) | QAT for arbitrary-precision dataflow |
| Cerebras WSE-3 | Cerebras, 2024 | [cerebras.ai](https://www.cerebras.ai/chip) | Wafer-scale, on-chip SRAM |
| Groq LPU | Groq | [groq.com](https://groq.com/) | SRAM-only deterministic inference |

---

**Next:** [Chapter 20 — Stacking Techniques](20_stacking.md) — putting it all together: which techniques compose, in what order, and the recipes that ship.

[← Back to Contents](./README.md)
