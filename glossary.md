---
title: "Glossary"
description: "Short, precise definitions of the terms used across the model-optimization atlas — from absmax and accumulator to zero-point — each linked to the chapter that develops it."
wide: true
---

[← Back to Contents](./README.md)

# Glossary

> **In one sentence:** Every term the atlas uses, defined in a line or two and linked to where it is developed.

<div class="glossary" markdown="1">

Absmax
: The largest absolute value in a tensor or group; the simplest way to set a symmetric scale, $s = \max\vert x\vert/ q_{\max}$. [Ch 3](03_quantization_fundamentals.md)

Accumulator
: The wider register that holds running sums in a low-precision dot product (INT32 for INT8 MACs). Its width bounds how long a dot product can be before overflow. [Ch 2](02_number_formats.md)

Act-order
: GPTQ option that quantizes input columns in order of decreasing Hessian diagonal (loudest inputs first). [Ch 7](07_llm_weight_only.md)

Activation sparsity
: Zeros in activations (after ReLU, or from thresholding) that let a kernel skip the matching weight columns. [Ch 13](13_sparsity.md)

Arithmetic intensity
: FLOPs performed per byte moved. Below the hardware’s ridge point a kernel is memory-bound. [Ch 1](01_landscape.md)

Attention sink
: Early tokens that receive large attention regardless of content; must be kept when evicting KV entries. [Ch 17](17_dynamic_inference.md)

Bits per weight (bpw)
: Storage per parameter including scales, zero-points and other metadata — e.g. 4.5 for NVFP4 and Q4_K. [Ch 3](03_quantization_fundamentals.md)

Block floating point (BFP)
: Integer mantissas sharing one exponent per block; the ancestor of MX formats. [Ch 2](02_number_formats.md)

Block scale
: A scale shared by a small block of values (16 in NVFP4, 32 in MX formats). [Ch 2](02_number_formats.md)

Calibration
: Choosing quantization ranges (scales, zero-points) from a small representative dataset. [Ch 4](04_calibration.md)

Clipping error
: Error on values outside the quantizer’s range; traded against rounding error. [Ch 4](04_calibration.md)

Computational invariance
: The property that a pre-norm transformer’s residual stream can be rotated by any orthogonal matrix, folded into the weights, without changing the function. [Ch 8](08_outliers_and_w4a4.md)

Dark knowledge
: Information in a teacher’s non-argmax probabilities (which wrong answers are plausible). [Ch 11](11_distillation.md)

Dataflow (spatial)
: Accelerator style with one hardware engine per layer and activations streamed between them. Also: the stationarity pattern of a systolic array. [Ch 19](19_dataflow_vs_npu.md)

Dequantization
: Mapping integer codes back to real values, $\hat x = s(q - z)$; ideally fused into the consuming kernel. [Ch 18](18_graph_optimization.md)

Distillation
: Training a student to match a teacher’s outputs (logits, features, relations) rather than labels. [Ch 11](11_distillation.md)

Double quantization
: Quantizing the quantization scales themselves (QLoRA: FP32 scales → 8 bits per 256 blocks). [Ch 12](12_lora_peft.md)

Dynamic quantization
: Activation scales computed at run time from each tensor or token. [Ch 3](03_quantization_fundamentals.md)

E4M3 / E5M2
: The two FP8 formats: 4 exponent + 3 mantissa bits (max 448) and 5 + 2 (max 57 344). [Ch 2](02_number_formats.md)

E8M0
: The 8-bit power-of-two scale format of OCP MX blocks. [Ch 2](02_number_formats.md)

Effective bits
: Average bits per weight across a mixed-precision model, used as a budget by AutoQuantize. [Ch 9](09_mixed_precision.md)

Equalization (CLE)
: Rescaling channels between consecutive layers to equalise their ranges without changing the function. [Ch 6](06_classic_ptq.md)

Fake quantization (QDQ)
: Quantize-then-dequantize nodes that simulate quantization in a floating-point graph. [Ch 3](03_quantization_fundamentals.md)

Flip rate
: Fraction of predictions (top-1 tokens, benchmark answers) that change after optimization. [Ch 22](22_evaluation_debugging.md)

Folding (dataflow)
: Choosing each layer’s parallelism (PE × SIMD) in a streaming design so pipeline stages balance. [Ch 19](19_dataflow_vs_npu.md)

Folding (BatchNorm)
: Absorbing BatchNorm’s affine map into the preceding convolution’s weights and bias. [Ch 18](18_graph_optimization.md)

Granularity
: How many values share one scale: per tensor, channel, token or group. [Ch 3](03_quantization_fundamentals.md)

Group size
: Number of consecutive weights sharing a scale in group-wise quantization (e.g. 128). [Ch 3](03_quantization_fundamentals.md)

Hessian (layer-wise)
: $H = XX^\top$ for a linear layer’s reconstruction loss; couples input channels and drives GPTQ/SparseGPT. [Ch 7](07_llm_weight_only.md)

Importance matrix (imatrix)
: llama.cpp’s per-channel activation statistics used to weight quantization error in GGUF. [Ch 7](07_llm_weight_only.md)

Incoherence processing
: Randomly rotating weights (Hadamard) so no entry is much larger than average before quantizing. [Ch 7](07_llm_weight_only.md)

Initiation interval (II)
: Cycles between successive inputs entering a pipeline; throughput = clock / II. [Ch 19](19_dataflow_vs_npu.md)

Integer-only inference
: Inference with integer arithmetic only, rescaling by fixed-point multipliers and shifts. [Ch 3](03_quantization_fundamentals.md)

KL divergence
: $\sum p \log(p/q)$; the distance used to compare an optimized model with the original and as the QAD loss. [Ch 22](22_evaluation_debugging.md)

KV cache
: Stored keys and values of past tokens in autoregressive attention; often the dominant memory at long context. [Ch 8](08_outliers_and_w4a4.md)

Lazy batch update
: GPTQ’s trick of applying a block of column errors to the rest of the matrix in one GEMM. [Ch 7](07_llm_weight_only.md)

Low-rank adapter (LoRA)
: A trainable product $BA$ added to frozen weights for parameter-efficient fine-tuning. [Ch 12](12_lora_peft.md)

Massive activations
: A few activation values thousands of times larger than the median, at fixed dimensions and tokens. [Ch 8](08_outliers_and_w4a4.md)

Memory-bound
: Limited by bytes moved rather than arithmetic; LLM decode at small batch is the canonical case. [Ch 1](01_landscape.md)

Mixed precision
: Different formats for different layers or tensors. [Ch 9](09_mixed_precision.md)

MX (Microscaling)
: OCP block-scaled formats: 32 elements sharing an E8M0 scale (MXFP8/6/4, MXINT8). [Ch 2](02_number_formats.md)

N:M sparsity
: At most N non-zeros in every M consecutive weights (2:4 on NVIDIA sparse tensor cores). [Ch 13](13_sparsity.md)

NF4
: 4-bit format with levels at Gaussian quantiles, used for QLoRA base weights. [Ch 2](02_number_formats.md)

NPU overlay
: Accelerator style that time-multiplexes one compute array across all layers. [Ch 19](19_dataflow_vs_npu.md)

NVFP4
: NVIDIA’s FP4 format: E2M1 values, an FP8 E4M3 scale per 16, an FP32 scale per tensor. [Ch 2](02_number_formats.md)

Observer
: The component that records statistics (min/max, histograms) to set quantization ranges. [Ch 4](04_calibration.md)

On-policy distillation
: Distilling on sequences sampled from the student, scored by the teacher. [Ch 11](11_distillation.md)

Outlier features
: Hidden dimensions with consistently huge activations in large transformers. [Ch 4](04_calibration.md)

Palettization
: Storing weights as indices into a small learned palette (k-means centroids). [Ch 15](15_low_rank_and_sharing.md)

Per-token quantization
: One activation scale per token (row of X), usually computed dynamically. [Ch 3](03_quantization_fundamentals.md)

Positive homogeneity
: $f(sx) = s f(x)$ for $s > 0$; holds for ReLU and enables CLE. [Ch 6](06_classic_ptq.md)

PTQ
: Post-training quantization: quantizing a trained model with little or no data and no weight training. [Ch 3](03_quantization_fundamentals.md)

QAD
: Quantization-aware distillation: QAT with a KL loss to the full-precision model. [Ch 11](11_distillation.md)

QAT
: Quantization-aware training with fake-quant in the forward pass and a straight-through gradient. [Ch 10](10_qat.md)

Reparameterization
: Training with a multi-branch structure that is algebraically merged into a single operator for inference. [Ch 16](16_compact_architectures.md)

Requantization
: Rescaling an INT32 accumulator to the next layer’s integer grid. [Ch 3](03_quantization_fundamentals.md)

Ridge point
: Peak FLOP/s divided by memory bandwidth; the arithmetic intensity where a roofline bends. [Ch 1](01_landscape.md)

Rotation (Hadamard)
: An orthogonal transform that spreads outlier energy over all channels before quantization. [Ch 8](08_outliers_and_w4a4.md)

Rounding error
: Error from snapping in-range values to the grid; ≈ $s^2/12$ under the uniform-noise model. [Ch 3](03_quantization_fundamentals.md)

Scale
: The grid spacing $s$ of a quantizer. [Ch 3](03_quantization_fundamentals.md)

Smoothing (SmoothQuant)
: Migrating activation outliers into weights with a per-channel scale folded into the preceding norm. [Ch 8](08_outliers_and_w4a4.md)

Speculative decoding
: Drafting several tokens cheaply and verifying them in one target pass with an exact acceptance rule. [Ch 17](17_dynamic_inference.md)

SQNR
: Signal-to-quantization-noise ratio in dB; ≈ 6.02 dB per bit. [Ch 3](03_quantization_fundamentals.md)

Stage (pipeline)
: Where a technique sits in the ten-stage application order of this atlas. [Ch 20](20_stacking.md)

Slimmable network
: One set of weights that runs at several widths; each width needs its own BatchNorm statistics. [Ch 16](16_compact_architectures.md)

Static quantization
: Activation scales fixed at calibration time. [Ch 3](03_quantization_fundamentals.md)

Straight-through estimator (STE)
: Treating rounding as the identity in the backward pass. [Ch 10](10_qat.md)

Streamlining
: Collapsing scale, BatchNorm and quantized activation into integer threshold comparisons (FINN). [Ch 19](19_dataflow_vs_npu.md)

Systolic array
: A grid of MAC units through which operands flow between neighbours; the core of most NPUs. [Ch 19](19_dataflow_vs_npu.md)

Tiling
: Splitting an operator into pieces that fit a memory level; sets data reuse. [Ch 18](18_graph_optimization.md)

Unfold
: Cutting a feature map into kernel-sized patches, one per column, so that a convolution becomes a matrix product. The step that brings GPTQ to CNNs. [Ch 7](07_llm_weight_only.md)

W4A16 / W8A8 / W4A4
: Weight bits / activation bits of a quantization scheme. [Ch 3](03_quantization_fundamentals.md)

Winograd convolution
: Computing 3×3 convolutions on small transformed tiles with 2.25× to 4× fewer multiplications. [Ch 18](18_graph_optimization.md)

Zero-point
: The integer that represents real zero in an asymmetric quantizer. [Ch 3](03_quantization_fundamentals.md)

</div>
