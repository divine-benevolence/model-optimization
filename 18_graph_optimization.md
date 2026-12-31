---
title: "Graph Optimization & Compilers"
description: "Same math, fewer wasted cycles: BatchNorm folding, operator fusion (conv–BN–ReLU, epilogues, FlashAttention), constant folding and dead/common-subexpression elimination, layout transforms and tiling, memory planning and buffer reuse, graph partitioning across heterogeneous devices, and kernel auto-tuning — with a toy compiler you can run."
techniques: [bnfold, fusion, constfold, layout, memplan, partition, autotune, winograd, patchinf]
related:
  - { id: langmod-cuda, why: "Writing and tuning the kernels compilers generate." }
  - { id: pytorch, why: "torch.compile, FX graphs and export." }
  - { id: vectorization, why: "Tiling, SIMD and memory hierarchies." }
---

[← Back to Contents](./README.md)

# Graph Optimization & Compilers

> **The one-sentence version:** A network is a graph of operators connected by tensors, and most of its runtime is spent moving those tensors between memory levels — so compilers win by folding constants into weights, fusing operators so intermediates never leave the chip, choosing layouts and tiles that match the hardware, packing buffers into the smallest arena, and searching for the fastest kernel per shape.

Graph optimization changes no number the model computes (up to floating-point reassociation) and costs no accuracy. It is nevertheless where large speed-ups often hide — a quantized model with unfused dequantization, or a CNN in the wrong memory layout, can be slower than the FP16 original. Every deployment toolchain (TensorRT, ONNX Runtime, OpenVINO, TVM, XLA, `torch.compile`, ExecuTorch, TFLite, vendor NPU compilers) implements the passes in this chapter; knowing them tells you what to expect and what to check.

## BatchNorm folding

{% include spec.html id="bnfold" %}

At inference, BatchNorm is a fixed per-channel affine map, $y = \gamma\frac{z - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$, applied to the conv output $z = Wx + b$. It folds into the conv:

$$W' = \frac{\gamma}{\sqrt{\sigma^2+\epsilon}}\, W,\qquad b' = \frac{\gamma\,(b - \mu)}{\sqrt{\sigma^2+\epsilon}} + \beta.$$

Always fold **before calibration** — the quantized tensor must be the folded weight — and simulate the folding during QAT (Chapter 10).

```python
import torch, torch.nn as nn
torch.manual_seed(0)
conv, bn = nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64)
with torch.no_grad():
    bn.running_mean.uniform_(-1, 1); bn.running_var.uniform_(0.5, 3); bn.weight.uniform_(0.5, 2); bn.bias.uniform_(-0.5, 0.5)
conv.eval(); bn.eval()

def fold(conv, bn):
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, padding=conv.padding, bias=True)
    with torch.no_grad():
        fused.weight.copy_(conv.weight * scale.reshape(-1, 1, 1, 1))
        fused.bias.copy_((conv.bias - bn.running_mean) * scale + bn.bias)
    return fused
x = torch.randn(8, 32, 28, 28)
with torch.no_grad(): diff = (bn(conv(x)) - fold(conv, bn)(x)).abs().max().item()
print(f"max |BN(conv(x)) - folded(x)| = {diff:.2e}")
w = conv.weight.detach(); wf = fold(conv, bn).weight.detach()
print(f"per-channel weight range spread (max/min of channel absmax): before {w.abs().amax((1,2,3)).max() / w.abs().amax((1,2,3)).min():.1f}, after folding {wf.abs().amax((1,2,3)).max() / wf.abs().amax((1,2,3)).min():.1f}")
```

```text
max |BN(conv(x)) - folded(x)| = 2.86e-06
per-channel weight range spread (max/min of channel absmax): before 1.0, after folding 7.5
```

The second line is why folding comes before calibration *and* why CLE (Chapter 6) exists: folding multiplies each channel by $\gamma/\sigma$, which can spread channel ranges far apart.

<details class="walk" id="walk-bnfold" data-walk="net/bnfold"><summary>BatchNorm folding: the normalisation disappears into the weights</summary></details>

## Operator fusion

{% include spec.html id="fusion" %}

Each unfused operator reads its inputs from DRAM and writes its output back. For memory-bound operators — activations, normalisation, residual adds, dequantization — that round trip *is* the runtime. **Fusion** computes a chain of operators in one kernel so intermediates stay in registers or on-chip SRAM:

- **Conv/GEMM + bias + activation (+ residual add + requantize)** — the *epilogue* of the matmul kernel.
- **Dequantize + GEMM** — weight-only kernels (Marlin, Machete) dequantize INT4 tiles in registers right before the tensor-core instruction; an unfused dequantize writes the whole BF16 weight back to memory and erases the benefit of quantization.
- **Elementwise chains** (GELU, scaling, dropout masks) — vertical fusion.
- **Attention** — FlashAttention tiles $QK^\top$, the softmax (with an online, rescaled running maximum and sum) and the multiplication by $V$ into one kernel, so the $N\times N$ score matrix never touches HBM.

```python
# DRAM traffic of a transformer MLP epilogue and of attention, unfused vs fused (bytes, BF16).
T, d, h = 4096, 4096, 14336            # tokens, model width, MLP width
B = 2
# up-proj output -> SiLU -> multiply with gate -> down-proj input
unfused = (T * h * B) * (1 + 1) * 3 + T * h * B                 # three elementwise ops: read+write each, plus the gate read
fused = T * h * B * 2                                           # GEMM epilogue writes the result once; gate read once
print(f"MLP activation epilogue: unfused {unfused / 1e9:5.2f} GB vs fused {fused / 1e9:5.2f} GB  ({unfused / fused:.1f}x less traffic)")
for N in (2048, 8192, 32768):
    heads, dh = 32, 128
    naive = heads * (N * N * B * 2 * 2 + 4 * N * dh * B)       # scores written+read, probs written+read, plus Q,K,V,O
    flash = heads * 4 * N * dh * B                               # only Q, K, V in and O out
    print(f"attention, N={N:6d}: materialised {naive / 1e9:8.2f} GB | FlashAttention {flash / 1e9:6.3f} GB ({naive / flash:6.0f}x)")
```

```text
MLP activation epilogue: unfused  0.82 GB vs fused  0.23 GB  (3.5x less traffic)
attention, N=  2048: materialised     1.14 GB | FlashAttention  0.067 GB (    17x)
attention, N=  8192: materialised    17.45 GB | FlashAttention  0.268 GB (    65x)
attention, N= 32768: materialised   275.95 GB | FlashAttention  1.074 GB (   257x)
```

<details class="walk" id="walk-fusion" data-walk="net/fusion"><summary>Operator fusion: one loop instead of three</summary></details>

## Constant folding, dead code and common subexpressions

{% include spec.html id="constfold" %}

Exported graphs are full of computation that does not depend on the input: shape arithmetic, weight transposes and reshapes, the dequantization of frozen quantized weights in a QDQ graph, scalar multiplications by constants. **Constant folding** evaluates them once at compile time; **dead-code elimination** removes nodes whose outputs are unused (training-only branches, debugging outputs); **common-subexpression elimination** merges identical computations (the same reshape or the same positional encoding computed twice). They are cheap and they *enable* later passes — a fusion pattern often only matches after the shape-computing subgraph around it has been folded away.

```python
# A toy graph IR and three classic passes.
graph = {   # name: (op, inputs)           — "x" is the runtime input; numbers are constants
    "w_t":    ("transpose", ["W"]),
    "scale":  ("mul", ["two", "half"]),           # 2 * 0.5 -> constant
    "w_s":    ("mul", ["w_t", "scale"]),
    "y1":     ("matmul", ["x", "w_s"]),
    "y2":     ("matmul", ["x", "w_s"]),           # duplicate of y1
    "z":      ("add", ["y1", "y2"]),
    "debug":  ("mul", ["y1", "two"]),             # never used
    "out":    ("relu", ["z"]),
}
consts = {"W": "W", "two": 2.0, "half": 0.5}
outputs = ["out"]

def constant_fold(g, c):
    changed = True
    while changed:
        changed = False
        for n, (op, ins) in list(g.items()):
            if all(i in c for i in ins):
                c[n] = f"{op}({', '.join(map(str, (c[i] for i in ins)))})"; del g[n]; changed = True
    return g, c

def cse(g):
    seen, alias = {}, {}
    for n, (op, ins) in list(g.items()):
        key = (op, tuple(alias.get(i, i) for i in ins))
        if key in seen: alias[n] = seen[key]; del g[n]
        else: seen[key] = n; g[n] = (op, list(key[1]))
    return g

def dce(g, outs):
    live, stack = set(), list(outs)
    while stack:
        n = stack.pop()
        if n in g and n not in live: live.add(n); stack += g[n][1]
    return {n: v for n, v in g.items() if n in live}

print("before:", len(graph), "nodes")
g, c = constant_fold(dict(graph), dict(consts)); print("after constant folding:", len(g), "nodes | folded:", {k: v for k, v in c.items() if k not in consts})
g = cse(g); print("after CSE:", len(g), "nodes")
g = dce(g, outputs); print("after DCE:", len(g), "nodes ->", g)
```

```text
before: 8 nodes
after constant folding: 5 nodes | folded: {'w_t': 'transpose(W)', 'scale': 'mul(2.0, 0.5)', 'w_s': 'mul(transpose(W), mul(2.0, 0.5))'}
after CSE: 4 nodes
after DCE: 3 nodes -> {'y1': ('matmul', ['x', 'w_s']), 'z': ('add', ['y1', 'y1']), 'out': ('relu', ['z'])}
```

<details class="walk" id="walk-constfold" data-walk="net/constfold"><summary>Constant folding, common subexpressions and dead code</summary></details>

## Layout transforms and tiling

{% include spec.html id="layout" %}

The same tensor can be laid out in memory many ways, and each kernel prefers one: **NCHW** (channels outer) suits per-channel loops on CPUs; **NHWC** (“channels-last”) puts the reduction dimension innermost for tensor cores and most NPUs; **blocked layouts** like NCHW16c (oneDNN) vectorise over 16 channels; quantized weight kernels use **interleaved** layouts so that one 128-bit load feeds a tensor-core fragment directly. A layout pass assigns layouts per operator and inserts the fewest transposes between them.

**Tiling** splits each operator into tiles that fit the fastest memory level available. For a GEMM with an on-chip buffer of $S$ bytes, square-ish output tiles of side $t$ with $3t^2 b \le S$ make DRAM traffic fall as $1/t$:

$$\text{traffic} \approx b\cdot MNK\left(\frac{1}{t_M} + \frac{1}{t_N}\right) + b\,MN.$$

```python
M = N = K = 4096; b = 1                                          # INT8 operands
for sram_kb in (64, 256, 1024, 4096):
    t = int(((sram_kb * 1024) / (3 * b)) ** 0.5) // 16 * 16       # tile side that fits A, B and C tiles
    traffic = b * M * N * K * (2 / t) + b * M * N
    print(f"SRAM {sram_kb:5d} KB -> tile {t:4d}x{t:<4d}: DRAM traffic {traffic / 1e9:6.2f} GB, intensity {2 * M * N * K / traffic:7.1f} OP/byte")
```

```text
SRAM    64 KB -> tile  144x144 : DRAM traffic   0.97 GB, intensity   141.5 OP/byte
SRAM   256 KB -> tile  288x288 : DRAM traffic   0.49 GB, intensity   278.2 OP/byte
SRAM  1024 KB -> tile  576x576 : DRAM traffic   0.26 GB, intensity   538.2 OP/byte
SRAM  4096 KB -> tile 1168x1168: DRAM traffic   0.13 GB, intensity  1022.2 OP/byte
```

Bigger on-chip memory buys arithmetic intensity — the reason NPUs and dataflow chips (Chapter 19) spend so much area on SRAM.

<details class="walk" id="walk-layout" data-walk="net/layout"><summary>Layout transforms: put together what is used together</summary></details>

## Winograd convolution

{% include spec.html id="winograd" %}

Most 3×3 convolutions can be computed with far fewer multiplications. **Winograd’s minimal filtering** (brought to CNNs by Lavin & Gray, 2016) transforms a small input tile and the kernel, multiplies elementwise, and transforms back:

$$Y = A^\top\big[(G K G^\top)\odot(B^\top X B)\big]A .$$

For F(2×2, 3×3) this takes 16 multiplications for four outputs instead of 36, which is 2.25× fewer. F(4×4, 3×3) saves 4×. The transforms contain only small constants. The difficulty is precision: the constants enlarge the intermediate values, and more so for larger tiles.

```python
import numpy as np
from scipy.signal import correlate2d
rng = np.random.default_rng(0)
F = {2: (np.array([[1,0,-1,0],[0,1,1,0],[0,-1,1,0],[0,1,0,-1]], float).T, np.array([[1,0,0],[.5,.5,.5],[.5,-.5,.5],[0,0,1]]),
         np.array([[1,0],[1,1],[1,-1],[0,-1]], float)),
     4: (np.array([[4,0,-5,0,1,0],[0,-4,-4,1,1,0],[0,4,-4,-1,1,0],[0,-2,-1,2,1,0],[0,2,-1,-2,1,0],[0,4,0,-5,0,1]], float).T,
         np.array([[1/4,0,0],[-1/6]*3,[-1/6,1/6,-1/6],[1/24,1/12,1/6],[1/24,-1/12,1/6],[0,0,1]]),
         np.array([[1,0,0,0],[1,1,1,1],[1,-1,1,-1],[1,2,4,8],[1,-2,4,-8],[0,0,0,1]], float))}
q8 = lambda v: np.round(v / np.abs(v).max() * 127) * np.abs(v).max() / 127     # one INT8 scale for the whole array
for m, (B, G, A) in F.items():
    X, K = rng.standard_normal((300, m + 2, m + 2)), rng.standard_normal((300, 3, 3)); K = q8(K); X = q8(X)
    ref = np.array([correlate2d(x, k, "valid") for x, k in zip(X, K)])
    U, V = G @ K @ G.T, B.T @ X @ B; y = lambda U, V: A.T @ (U * V) @ A
    e = lambda o: np.linalg.norm(o - ref) / np.linalg.norm(ref)
    U8 = q8(U.transpose(1, 2, 0).reshape(-1, 300)); tap = lambda Z: np.stack([[q8(Z[:, i, j]) for j in range(m + 2)] for i in range(m + 2)]).transpose(2, 0, 1)
    print(f"F({m}x{m},3x3): multiplications {9 * m * m} -> {(m + 2) ** 2} ({9 * m * m / (m + 2) ** 2:.2f}x fewer) | error in float {e(y(U, V)):.0e}"
          f" | INT8 in the transformed domain {e(y(q8(U), q8(V))):.3f} | with one scale per tap {e(y(tap(U), tap(V))):.3f}")
```

```text
F(2x2,3x3): multiplications 36 -> 16 (2.25x fewer) | error in float 2e-16 | INT8 in the transformed domain 0.021 | with one scale per tap 0.017
F(4x4,3x3): multiplications 144 -> 36 (4.00x fewer) | error in float 1e-15 | INT8 in the transformed domain 1.100 | with one scale per tap 0.105
```

That is why CPU libraries use F(4×4) for FP32 and often F(2×2), or wider intermediates, for INT8. Per-tap scales or Winograd-aware QAT make the larger tile usable. Winograd applies only to stride-1 convolutions with small kernels, so it favours VGG- and RepVGG-style networks and does nothing for 1×1 or depthwise-heavy ones. It also conflicts with weight sparsity: the transformed kernel is dense.

<details class="walk" id="walk-winograd" data-walk="net/winograd"><summary>Winograd: fewer multiplications for a 3-tap filter</summary></details>

## Memory planning and buffer reuse

{% include spec.html id="memplan" %}

Activations live only between the operator that produces them and the last one that consumes them. A **memory planner** computes those lifetimes over the chosen execution order and packs all tensors into a single arena so that tensors whose lifetimes do not overlap share memory. It is an interval-packing problem (NP-hard in general); greedy heuristics — place tensors largest-first at the lowest offset that does not collide with any tensor alive at the same time — get close to the lower bound (the peak of simultaneously live bytes). In-place operators (ReLU, residual add into one of its inputs) and views (reshapes) shrink it further. On microcontrollers and NPUs with fixed SRAM, the planner’s result *is* the deployability check.

<figure class="algo" data-intro="Greedy-by-size offset assignment, as used in TFLite-style arena planners.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Arena memory planning (greedy by size)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>tensors tᵢ with size sᵢ and lifetime [firstᵢ, lastᵢ] in the execution order</div>
<ol class="algo-lines">
<li data-note="Big tensors are hardest to fit; place them first.">sort tensors by size, descending</li>
<li data-note="Each tensor gets an offset in one shared buffer.">for t in sorted tensors:</li>
<li class="i1" data-note="Only tensors alive at the same time as t can conflict.">C ← placed tensors whose lifetimes overlap t’s</li>
<li class="i1" data-note="Scan the gaps between conflicting tensors (sorted by offset) and take the lowest gap large enough for t.">offset(t) ← lowest offset where [offset, offset + s_t) misses every interval of C</li>
<li data-note="The arena size is the highest end offset. Compare with the lower bound: the peak of live bytes at any step.">arena ← max_t offset(t) + s_t</li>
</ol>
<div class="algo-sig"><b>out</b>offsets for every tensor in one arena, close to the peak-live-bytes lower bound</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

```python
# A MobileNet-like chain with two skip connections: (name, size KB, first step, last step)
tensors = [("in", 150, 0, 1), ("a", 400, 1, 2), ("b", 400, 2, 4), ("c", 200, 3, 4), ("d", 200, 4, 7),
           ("e", 600, 5, 6), ("f", 600, 6, 7), ("g", 100, 7, 9), ("h", 300, 8, 9), ("out", 50, 9, 10)]

def plan(ts):
    placed = []
    for name, size, s, e in sorted(ts, key=lambda t: -t[1]):
        conflicts = sorted((o, o + sz) for (_, sz, s2, e2, o) in placed if not (e2 < s or e < s2))
        off = 0
        for lo, hi in conflicts:
            if off + size <= lo: break
            off = max(off, hi)
        placed.append((name, size, s, e, off))
    return placed
p = plan(tensors)
arena = max(o + sz for (_, sz, _, _, o) in p)
naive = sum(sz for _, sz, _, _ in tensors)
lower = max(sum(sz for _, sz, s, e in tensors if s <= step <= e) for step in range(11))
print(f"one buffer per tensor: {naive} KB | greedy arena: {arena} KB | lower bound (peak live): {lower} KB")
for name, sz, s, e, o in sorted(p, key=lambda t: t[2]): print(f"  {name:3s} [{s},{e}] {sz:4d} KB at offset {o:4d}")
```

```text
one buffer per tensor: 3000 KB | greedy arena: 1400 KB | lower bound (peak live): 1400 KB
  in  [0,1]  150 KB at offset  400
  a   [1,2]  400 KB at offset    0
  b   [2,4]  400 KB at offset  400
  c   [3,4]  200 KB at offset    0
  d   [4,7]  200 KB at offset 1200
  e   [5,6]  600 KB at offset    0
  f   [6,7]  600 KB at offset  600
  g   [7,9]  100 KB at offset  300
  h   [8,9]  300 KB at offset    0
  out [9,10]   50 KB at offset  400
```

Beyond planning, the execution order itself can be changed to reduce the peak (re-ordering branches), and for microcontrollers **patch-based inference** (MCUNetV2) runs the memory-heavy early layers patch by patch so the largest activation never exists in full.

<div class="lab" data-lab="arena" id="lab-arena"><noscript>Interactive lab: Ten buffers with their lifetimes: place them one by one, in order, or largest first, and compare the arena.</noscript></div>

<details class="walk" id="walk-memplan" data-walk="net/memplan"><summary>Memory planning: tensors take turns in one arena</summary></details>

### Patch-based inference: when the first layers do not fit

{% include spec.html id="patchinf" %}

On a microcontroller the limit is peak SRAM, and a CNN’s peak is nearly always in its first few layers, where resolution is high. **MCUNetV2** (Lin et al., 2021) runs that first stage one image patch at a time and joins the results once the resolution has dropped. Patches must overlap by the receptive field of the stage, and that overlap is computed twice.

```python
# Peak activation memory (INT8 bytes) of the first stage of a small MobileNet-like CNN: (kernel, stride, output channels)
stage, H, Cin = [(3, 2, 16), (3, 1, 16), (3, 2, 24), (3, 1, 24), (3, 2, 40)], 160, 3
def run(size):                                                    # size of the square input region -> (peak bytes, MACs)
    h, c, peak, macs = size, Cin, 0, 0
    for k, s, out in stage:
        o = -(-h // s); peak = max(peak, h * h * c + o * o * out); macs += o * o * out * c * k * k; h, c = o, out
    return peak, macs, h
halo = 0                                                           # extra input pixels needed on each side, from the last layer back
for k, s, _ in reversed(stage): halo = halo * s + (k // 2)
full, m0, out = run(H); joined = out * out * stage[-1][2]
print(f"whole image: peak {full / 1024:.0f} KB, {m0 / 1e6:.1f} M MACs; stage output {joined / 1024:.0f} KB; halo {halo} px per side")
for n in (2, 4, 5):
    p, m, _ = run(H // n + 2 * halo); print(f"{n}x{n} patches: peak {(p + joined) / 1024:5.0f} KB (output buffer included), {n * n * m / m0:.2f}x the MACs of this stage")
```

```text
whole image: peak 200 KB, 34.8 M MACs; stage output 16 KB; halo 13 px per side
2x2 patches: peak   103 KB (output buffer included), 1.80x the MACs of this stage
4x4 patches: peak    50 KB (output buffer included), 2.84x the MACs of this stage
5x5 patches: peak    42 KB (output buffer included), 3.45x the MACs of this stage
```

The count above pads every patch on all sides, so it is a slight overestimate. MCUNetV2 also moves receptive field from the early stage to the later ones during architecture search, which shrinks the halo.

<details class="walk" id="walk-patchinf" data-walk="net/patchinf"><summary>Patch-based inference: run the first layers piece by piece</summary></details>

## Graph partitioning and placement

{% include spec.html id="partition" %}

Real deployments are heterogeneous: an NPU supports most operators, the CPU or DSP handles the rest; a large model spans several accelerators. A **partitioner** assigns each operator to a device and inserts transfers, minimising latency (or balancing pipeline stages). The trap is the **fallback cliff**: one unsupported operator in the middle of a network forces two device transfers (and often a quantize/dequantize pair) per inference, which can cost more than everything the NPU saves.

```python
# Latency of a 20-op network on an NPU with CPU fallback. Input arrives on, and output returns to, the host CPU.
npu_ms, cpu_ms, transfer_ms = 0.2, 2.0, 1.5                 # per op on each device, per device switch
def latency(supported):
    t, dev = 0.0, "cpu"
    for ok in supported:
        want = "npu" if ok else "cpu"
        if want != dev: t += transfer_ms; dev = want
        t += npu_ms if ok else cpu_ms
    return t + (transfer_ms if dev != "cpu" else 0)          # results go back to the host
print(f"all ops on NPU               : {latency([True] * 20):5.1f} ms")
print(f"one unsupported op mid-graph : {latency([i != 10 for i in range(20)]):5.1f} ms")
print(f"one unsupported op at the end: {latency([i != 19 for i in range(20)]):5.1f} ms")
print(f"everything on the CPU        : {latency([False] * 20):5.1f} ms")
```

```text
all ops on NPU               :   7.0 ms
one unsupported op mid-graph :  11.8 ms
one unsupported op at the end:   8.8 ms
everything on the CPU        :  40.0 ms
```

Fixes, in order of preference: replace the operator with a supported equivalent before export (e.g. GELU → a supported approximation, a custom op → standard ops); move the unsupported work to the start or end of the graph; implement it as a custom NPU kernel. TVM’s BYOC, ONNX Runtime execution providers, ExecuTorch delegates and Qualcomm QNN all expose the partition so you can inspect it.

<details class="walk" id="walk-partition" data-walk="net/partition"><summary>Graph partitioning: which processor runs which layer</summary></details>

## Kernel auto-tuning

{% include spec.html id="autotune" %}

For a given operator and shape, the fastest kernel depends on tile sizes, unroll factors, vector widths, pipeline stages and thread-block shapes — a search space of thousands to millions of configurations, with performance that is hard to predict analytically. **Auto-tuning** searches it on the real device: AutoTVM (2018) with templates and a learned cost model, **Ansor** (2020) generating the templates itself, MetaSchedule (2022) unifying both; Triton’s `@triton.autotune` over user-listed configs; `torch.compile(mode="max-autotune")` benchmarking Triton and library candidates per shape; TensorRT’s tactic selection at engine build.

```python
# no-run — Triton: let the autotuner pick tile sizes per (M, N, K)
import triton, triton.language as tl

@triton.autotune(
    configs=[triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=w, num_stages=s)
             for bm in (64, 128) for bn in (64, 128, 256) for bk in (32, 64) for w in (4, 8) for s in (3, 4)],
    key=["M", "N", "K"],                 # re-tune whenever the problem shape changes
)
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    ...

# and at the framework level:
# model = torch.compile(model, mode="max-autotune")   # benchmarks Triton templates vs cuBLAS per shape
```

<div class="callout practice"><span class="ct">In practice — what to check after export</span>
<p>(1) Count the kernels per layer in a profiler trace (Nsight Systems, PyTorch profiler, vendor tools): an INT4/FP8 model should show fused dequant-GEMM kernels, not separate dequantize ops. (2) Look for layout transposes between layers. (3) Check the partition report for CPU fallbacks. (4) Compare the arena size with the device’s SRAM. (5) Re-tune (or rebuild the engine) when shapes change — batch size and sequence length change the best kernel.</p>
</div>

<div class="callout ponder"><span class="ct">Open question</span>
<p>Fusion is constrained by what a single kernel can keep on chip. Blackwell-class GPUs, wafer-scale chips and dataflow fabrics keep much more on chip, so the natural fusion boundary moves from “an operator” to “a layer” to “the whole model” (Chapter 19). At what point does graph optimization stop being a set of passes and become the hardware mapping problem itself?</p>
</div>

<details class="walk" id="walk-autotune" data-walk="net/autotune"><summary>Kernel auto-tuning: measure, do not guess</summary></details>

## Crossing over: compilers do not care what the model is called

| CNN practice | LLM counterpart |
|---|---|
| Fold BatchNorm into the convolution | Fold smoothing scales and rotations into the neighbouring weights |
| Conv + ReLU + requantize fusion | Fused attention kernels (FlashAttention) and gated-MLP fusion |
| Patch-based inference to bound peak memory | Chunked prefill: process a long prompt in pieces |
| Tiling to fit on-chip SRAM | Block-wise matmul scheduling, KV-cache paging |
| Winograd: fewer multiplications for 3×3 | No common equivalent. Strassen-type matmuls exist but lose precision, and tensor cores are already cheap |
| Q/DQ placement decides which kernels are selected | The same in ONNX and TensorRT for transformer exports. ModelOpt’s ONNX Autotune (2026) searches placements and keeps only those that measure faster |

## Key Takeaways

- BatchNorm folds exactly into the preceding conv; fold before calibrating, simulate during QAT.
- Fusion keeps intermediates on chip; for memory-bound ops it is the whole speed-up, and unfused dequantization erases quantization’s benefit.
- Constant folding, CSE and DCE are cheap and unlock later fusions.
- Layouts must match the kernel; larger tiles (more SRAM) raise arithmetic intensity.
- Memory planning packs tensors by lifetime into one arena near the peak-live lower bound — the deployability test on MCUs and NPUs.
- Partition to avoid fallback cliffs; auto-tune per shape on the real device.
- Winograd removes 2.25× to 4× of the multiplications of 3×3 stride-1 convolutions, at the price of numerical range; INT8 needs small tiles or per-tap scales.
- Patch-based inference trades a little recomputation for a much lower memory peak on microcontrollers.

## Check Yourself

<details class="check"><summary>A conv has no bias and is followed by BN with γ = 2, β = 0.5, μ = 1, σ² = 4 (ε ≈ 0) on one channel. What are the folded weight scale and bias?</summary>
<p>Scale γ/σ = 2/2 = 1, so W′ = W; b′ = γ(0 − μ)/σ + β = 2(−1)/2 + 0.5 = −0.5.</p></details>
<details class="check"><summary>Why does an unfused dequantize-then-GEMM path make a W4A16 model slower than BF16?</summary>
<p>The dequantize op reads the INT4 weights and writes a full BF16 copy to memory, which the GEMM then reads again — more traffic than reading BF16 weights directly. The benefit of 4-bit weights only appears when dequantization happens in registers inside the GEMM.</p></details>
<details class="check"><summary>Why does FlashAttention reduce HBM traffic by a factor that grows with sequence length?</summary>
<p>Naive attention writes and reads the N × N score and probability matrices (O(N²) bytes per head); FlashAttention keeps tiles of them on chip with an online softmax and only moves Q, K, V and O (O(N·d)). The ratio grows roughly as N/d.</p></details>
<details class="check"><summary>What is the lower bound on an arena memory plan, and why can greedy planning exceed it?</summary>
<p>The maximum over execution steps of the total size of simultaneously live tensors. Greedy offset assignment can leave gaps (fragmentation) that no later tensor fits into, so the arena can exceed the bound; better orderings or smarter packing close the gap.</p></details>
<details class="check"><summary>Why is a single unsupported operator in the middle of a network worse than the same operator at the end?</summary>
<p>Mid-graph, it forces a transfer NPU → CPU and then CPU → NPU again (two extra transfers, often with quantize/dequantize). At the end, the graph leaves the NPU once — a transfer it had to make anyway to return results to the host — so the fallback costs only the slow CPU execution of that op.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Quantization and Training of Neural Networks for Integer-Arithmetic-Only Inference | Jacob et al., CVPR 2018 | [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | BN folding |
| TVM | Chen et al., OSDI 2018 | [arXiv:1802.04799](https://arxiv.org/abs/1802.04799) | Graph-level and operator-level optimization |
| Learning to Optimize Tensor Programs (AutoTVM) | Chen et al., NeurIPS 2018 | [arXiv:1805.08166](https://arxiv.org/abs/1805.08166) | Learned cost models |
| Ansor | Zheng et al., OSDI 2020 | [arXiv:2006.06762](https://arxiv.org/abs/2006.06762) | Template-free auto-scheduling |
| MetaSchedule | Shao et al., NeurIPS 2022 | [arXiv:2205.13603](https://arxiv.org/abs/2205.13603) | Unified tuning |
| FlashAttention | Dao et al., NeurIPS 2022 | [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) | IO-aware fused attention |
| FlashAttention-3 | Shah et al., 2024 | [arXiv:2407.08608](https://arxiv.org/abs/2407.08608) | Hopper, FP8 attention |
| PyTorch 2 (TorchDynamo / TorchInductor) | Ansel et al., ASPLOS 2024 | [doi](https://doi.org/10.1145/3620665.3640366) | torch.compile |
| Efficient Memory Management for Deep Neural Net Inference | Pisarchyk & Lee, 2020 | [arXiv:2001.03288](https://arxiv.org/abs/2001.03288) | Offset-assignment strategies |
| MCUNetV2: Memory-Efficient Patch-based Inference | Lin et al., NeurIPS 2021 | [arXiv:2110.15352](https://arxiv.org/abs/2110.15352) | Patch-based inference |
| Bring Your Own Codegen to Deep Learning Compiler | Chen et al., 2021 | [arXiv:2105.03215](https://arxiv.org/abs/2105.03215) | Partitioning to accelerators |
| ONNX Runtime graph optimizations | Microsoft | [docs](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html) | Optimization levels |
| Triton | Tillet et al., MAPL 2019 | [doi](https://doi.org/10.1145/3315508.3329973) | Autotuned GPU kernels |
| Fast Algorithms for Convolutional Neural Networks | Lavin & Gray, CVPR 2016 | [arXiv:1509.09308](https://arxiv.org/abs/1509.09308) | Winograd convolution |
| Going Further With Winograd Convolutions: Tap-Wise Quantization | 2022 | [arXiv:2209.12982](https://arxiv.org/abs/2209.12982) | Per-tap scales for F(4×4) |
| MCUNetV2 | Lin et al., NeurIPS 2021 | [arXiv:2110.15352](https://arxiv.org/abs/2110.15352) | Patch-based inference |

---

**Next:** [Chapter 19 — Dataflow vs NPU Processing](19_dataflow_vs_npu.md) — two fundamentally different ways to build an accelerator, and how each changes which optimizations matter.

[← Back to Contents](./README.md)
