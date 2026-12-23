---
title: "Toolkits & Workflows"
description: "The 2026 toolchain for model optimization — NVIDIA ModelOpt and TensorRT-LLM, llm-compressor and vLLM, torchao, bitsandbytes, GPTQModel, AutoRound, Intel NNCF/OpenVINO, AMD Quark, Qualcomm AIMET, Apple coremltools, ExecuTorch/LiteRT, ONNX Runtime, llama.cpp, Brevitas/FINN/hls4ml, TVM — what each is best at, a day-one workflow, code for the common paths, and the export formats that connect them."
techniques: []
related:
  - { id: huggingface, why: "Transformers quantization integrations and the Hub." }
  - { id: langmod-serve, why: "Serving engines that consume these checkpoints." }
  - { id: nvidia, why: "The NVIDIA software stack end to end." }
---

[← Back to Contents](./README.md)

# Toolkits & Workflows

> **The one-sentence version:** Pick the toolkit that belongs to your *deployment target* — its exporter is the part you cannot replace — run the cheapest safe step first, measure, and escalate only where the measurements say you must.

APIs in this chapter reflect the toolkits as of December 2026 and change often; snippets marked `no-run` need a GPU, a model download or a vendor SDK and show the shape of each API rather than a pinned version. Check each project’s documentation for the release you install.

## The toolkit map

| Toolkit | From | Strongest at | Typical output | Targets |
|---|---|---|---|---|
| **Model Optimizer (ModelOpt)** | NVIDIA | FP8 / NVFP4 / INT4-AWQ PTQ, AutoQuantize, QAT & QAD, 2:4 sparsity, Minitron pruning, distillation, EAGLE drafter training, ONNX Autotune (keeps a Q/DQ pair only where TensorRT measures faster) | HF checkpoints for TensorRT-LLM, vLLM, SGLang | NVIDIA GPUs |
| **TensorRT / TensorRT-LLM** | NVIDIA | engine build, fused kernels, in-flight batching, speculative decoding | engines / served endpoints | NVIDIA GPUs |
| **llm-compressor** | vLLM project | GPTQ, AWQ, SmoothQuant, SparseGPT, FP8, NVFP4/MXFP4 recipes in one `oneshot` call | `compressed-tensors` checkpoints | vLLM (NVIDIA, AMD, …) |
| **torchao** | PyTorch | INT4/INT8 weight-only, float8 training and inference, MX formats, QAT, sparsity | quantized `nn.Module`s, HF / vLLM / ExecuTorch | GPUs, CPUs, mobile |
| **bitsandbytes** | community / HF | LLM.int8(), NF4/FP4 for QLoRA | in-memory quantized models | CUDA (+ others) |
| **GPTQModel · AutoRound** | community · Intel | GPTQ / signed-gradient rounding, export to many formats | GPTQ / AWQ / GGUF / AutoRound checkpoints | GPUs, CPUs |
| **NNCF / OpenVINO · Neural Compressor** | Intel | accuracy-aware PTQ, INT4/INT8 LLM weight compression, QAT, pruning | OpenVINO IR | Intel CPU/GPU/NPU |
| **Quark** | AMD | FP8, MXFP4/MXFP6, INT8, mixed precision | quantized checkpoints, ONNX | AMD Instinct, Ryzen AI |
| **AIMET** | Qualcomm | CLE, bias correction, AdaRound, Sequential MSE, AdaScale, QAT, AMP | encodings + ONNX / QNN | Snapdragon NPU/DSP |
| **Model Compression Toolkit (MCT)** | Sony | gradient-based PTQ (its “GPTQ”, see [Chapter 23](23_cross_over.md)), mixed precision, structured pruning, data generation | quantized PyTorch / Keras models, IMX500 export | edge vision sensors |
| **Torch-Pruning** | community | DepGraph structural pruning of CNNs, ViTs and LLMs | smaller dense PyTorch models | everything |
| **coremltools** | Apple | palettization, linear quantization, pruning | Core ML packages | Apple Neural Engine, GPU, CPU |
| **ExecuTorch · LiteRT (TFLite)** | Meta / PyTorch · Google | on-device runtimes with XNNPACK, Core ML, QNN, Vulkan delegates | `.pte` · `.tflite` | phones, MCUs, edge |
| **ONNX Runtime quantization** | Microsoft | static/dynamic QDQ INT8, 4-bit weight-only matmuls | QDQ ONNX | CPUs, GPUs, NPUs via EPs |
| **llama.cpp / GGUF · ExLlama** | community | k-quants, imatrix, CPU/Metal/CUDA kernels · EXL2/EXL3 | `.gguf` · EXL files | laptops, desktops |
| **Brevitas · QONNX · FINN · hls4ml** | AMD Research / community | arbitrary-precision QAT and dataflow compilation | QONNX → FPGA bitstreams | FPGAs |
| **TVM · IREE · XLA** | Apache / OpenXLA | graph compilation, auto-tuning, BYOC partitioning | compiled modules | everything |

<aside class="side"><span class="sk">rule of thumb</span>The exporter decides. If the model ships on TensorRT-LLM, quantize with ModelOpt; on vLLM, llm-compressor (or ModelOpt’s vLLM export); on a Snapdragon, AIMET; on Apple silicon, coremltools; on an FPGA, Brevitas. Research methods are only useful once they reach that exporter.</aside>

## A day-one workflow

1. **Baseline and profile.** Measure accuracy (Chapter 22) and latency/throughput on the target at the real batch sizes and sequence lengths. Profile where time goes — matmuls, attention, KV traffic, host overhead (Chapter 1).
2. **Read the hardware.** Which formats does it compute natively, at what granularity? (Hopper: FP8; Blackwell: FP4; phone NPUs: per-tensor INT8, sometimes INT4 weights; FPGAs: anything.)
3. **Take the cheapest safe step.** FP8 W8A8 + FP8 KV on Hopper/Blackwell; INT8 PTQ with CLE on an NPU; AWQ/GPTQ W4A16 or Q4_K_M locally. Evaluate.
4. **Escalate by measurement.** If the gap is too large: per-layer sensitivity and mixed precision (Chapter 9) → transforms (Chapter 8) → QAD/QAT (Chapters 10–11). If the model is still too slow or too big: structural pruning + distillation (Chapter 14), speculative decoding (Chapter 17).
5. **Export, compile and profile again.** Check for fused kernels, fallbacks and layout transposes (Chapter 18).
6. **Lock it in.** Save the recipe (toolkit version, calibration data hash, seeds), the evaluation suite and the performance numbers together; rerun them on every model update.

## Common paths in code

### NVIDIA GPUs: ModelOpt → TensorRT-LLM / vLLM

```python
# no-run — NVFP4 PTQ with ModelOpt, exported as a Hugging Face checkpoint for TensorRT-LLM / vLLM / SGLang
import torch, modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "Qwen/Qwen3-32B"
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="cuda")
tok = AutoTokenizer.from_pretrained(name)
calib = [tok(t, return_tensors="pt").input_ids.cuda() for t in calibration_texts[:512]]

def forward_loop(m):
    for ids in calib: m(ids)

model = mtq.quantize(model, mtq.NVFP4_DEFAULT_CFG, forward_loop)      # or FP8_DEFAULT_CFG, INT4_AWQ_CFG
mtq.print_quant_summary(model)
export_hf_checkpoint(model, export_dir="qwen3-32b-nvfp4")
```

```bash
# serve the exported checkpoint (FP8 KV cache, EAGLE-3 drafter)
vllm serve ./qwen3-32b-nvfp4 --kv-cache-dtype fp8 \
  --speculative-config '{"method": "eagle3", "model": "./qwen3-32b-eagle3", "num_speculative_tokens": 3}'
```

### vLLM-native: llm-compressor

```python
# no-run — FP8 dynamic W8A8 (Hopper) and NVFP4 (Blackwell) with llm-compressor
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

oneshot(model="meta-llama/Llama-3.3-70B-Instruct",
        recipe=QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"]),
        output_dir="llama-3.3-70b-fp8-dynamic")                     # FP8 dynamic needs no calibration data

oneshot(model="meta-llama/Llama-3.3-70B-Instruct", dataset="ultrachat_200k", num_calibration_samples=512,
        recipe=QuantizationModifier(targets="Linear", scheme="NVFP4", ignore=["lm_head"]),
        output_dir="llama-3.3-70b-nvfp4")
```

### PyTorch-native: torchao

```python
# no-run — torchao: INT4 weight-only and FP8 dynamic activation/weight
from torchao.quantization import quantize_, Int4WeightOnlyConfig, Float8DynamicActivationFloat8WeightConfig

quantize_(model, Int4WeightOnlyConfig(group_size=128))                  # W4A16 for batch-1 latency
# or
quantize_(model, Float8DynamicActivationFloat8WeightConfig())           # FP8 W8A8 on Hopper/Ada/Blackwell
model = torch.compile(model, mode="max-autotune")                       # fuse dequant + GEMM, autotune
```

### Snapdragon: AIMET

```python
# no-run — AIMET (aimet_torch 2.x): simulate INT8/INT4, apply Sequential MSE, compute encodings, export for QNN
from aimet_torch.quantsim import QuantizationSimModel
from aimet_torch.seq_mse import apply_seq_mse, SeqMseParams

sim = QuantizationSimModel(model, dummy_input=dummy, default_param_bw=4, default_output_bw=8)
apply_seq_mse(sim, calib_loader, SeqMseParams(num_batches=20))       # per-channel weight encodings by output MSE
sim.compute_encodings(lambda m: [m(x) for x, _ in calib_loader])      # activation ranges
sim.export(path="./export", filename_prefix="model_w4a8", dummy_input=dummy)
```

### Intel: NNCF / OpenVINO

```python
# no-run — NNCF: INT8 PTQ for a CNN; INT4/INT8 mixed weight compression for an LLM
import nncf, openvino as ov

ov_model = ov.convert_model(torch_model, example_input=example)
int8 = nncf.quantize(ov_model, nncf.Dataset(calib_loader, lambda batch: batch[0]))

llm_int4 = nncf.compress_weights(ov_llm, mode=nncf.CompressWeightsMode.INT4_ASYM,
                                 group_size=128, ratio=0.8)            # 80 % of layers INT4, the rest INT8
```

### Any runtime: ONNX Runtime

```python
# no-run — ONNX Runtime static INT8 (QDQ, per-channel weights, entropy calibration)
from onnxruntime.quantization import quantize_static, QuantFormat, QuantType, CalibrationMethod

quantize_static("model.onnx", "model.int8.onnx", calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.Entropy)
```

### FPGAs: Brevitas → QONNX → FINN

```python
# no-run — Brevitas: per-layer arbitrary bit-widths, exported to QONNX for FINN
import torch.nn as nn, brevitas.nn as qnn
from brevitas.export import export_qonnx

net = nn.Sequential(
    qnn.QuantIdentity(bit_width=8, return_quant_tensor=True),
    qnn.QuantConv2d(3, 32, 3, weight_bit_width=4, bias=False), nn.BatchNorm2d(32), qnn.QuantReLU(bit_width=4),
    qnn.QuantConv2d(32, 64, 3, weight_bit_width=2, bias=False), nn.BatchNorm2d(64), qnn.QuantReLU(bit_width=2),
)
# ... QAT ...
export_qonnx(net, input_t=torch.randn(1, 3, 32, 32), export_path="net.qonnx")   # then FINN: streamline, fold, synthesize
```

## Export formats

| Format | Carries | Consumed by |
|---|---|---|
| Hugging Face + `compressed-tensors` | packed weights, scales, quantization config | vLLM, SGLang, Transformers |
| ModelOpt HF checkpoint (FP8/NVFP4/INT4) | quantized weights, scales, `hf_quant_config.json` | TensorRT-LLM, vLLM, SGLang |
| GPTQ / AWQ safetensors | INT4 packed weights, scales/zeros, `g_idx` | Marlin/Machete/ExLlama kernels, most servers |
| GGUF | k-quant / IQ blocks, metadata, tokenizer | llama.cpp, Ollama, LM Studio |
| ONNX QDQ | Q/DQ node pairs around FP ops | ONNX Runtime, TensorRT, OpenVINO, NPU EPs |
| OpenVINO IR | compressed weights, FakeQuantize | OpenVINO |
| QNN context / DLC | encodings, NPU-compiled graph | Qualcomm runtimes |
| Core ML `.mlpackage` | palettized / linear-quantized weights | Apple devices |
| ExecuTorch `.pte` · LiteRT `.tflite` | quantized graph + delegate partitions | on-device runtimes |
| QONNX | arbitrary-precision quantizers | FINN, hls4ml |
| TensorRT engine | fully compiled, device-specific | TensorRT runtime |

<div class="callout pitfall"><span class="ct">Pitfall — the format round trip</span>
<p>Converting between quantized formats (GPTQ → GGUF, AWQ → ONNX) usually <em>re-quantizes</em>, sometimes silently with a different group size or symmetric/asymmetric choice. Quantize once, from the BF16 model, directly into the target format, with that format’s own toolkit.</p>
</div>

<div class="callout ponder"><span class="ct">Open question</span>
<p>Every vendor ships its own quantizer because every vendor’s exporter encodes its own kernels’ assumptions. Formats like MX and compressed-tensors are attempts at a shared contract. Will optimization methods converge on a few portable formats, or will the format remain the hardware vendor’s moat?</p>
</div>

<div class="lab" data-lab="plug" id="lab-plug"><noscript>Interactive lab: Choose where the model will run and a toolkit; see whether they share a file format, and what to use if not.</noscript></div>

## Key Takeaways

- The deployment target’s exporter decides the toolkit; research methods matter once they reach it.
- Start with the cheapest safe step for the hardware (FP8 on Hopper/Blackwell, INT8 + CLE on NPUs, W4A16 locally) and escalate by measurement.
- ModelOpt / llm-compressor / torchao cover datacenter GPUs; AIMET, coremltools, NNCF, Quark and ExecuTorch cover vendor edge targets; Brevitas/FINN cover FPGAs.
- Quantize once, from BF16, into the final format; format conversions re-quantize.
- Version the recipe, calibration data and evaluation together.

## Check Yourself

<details class="check"><summary>You must ship a Llama-class model on H100s with vLLM. Which first step and which toolkit?</summary>
<p>FP8 W8A8 with dynamic per-token activations and an FP8 KV cache, produced with llm-compressor (FP8_DYNAMIC, no calibration data) or ModelOpt’s FP8 config, exported to a vLLM-compatible checkpoint. Escalate to W4A8/INT4 weights only if memory requires it.</p></details>
<details class="check"><summary>Why is converting a GPTQ checkpoint to GGUF worse than quantizing the BF16 model to GGUF directly?</summary>
<p>The conversion dequantizes the GPTQ weights and re-quantizes them on GGUF’s block grid, adding a second rounding error and losing GPTQ’s error compensation, which was tuned for its own grid. Direct GGUF quantization (with an imatrix) rounds once on the final grid.</p></details>
<details class="check"><summary>A Snapdragon deployment loses 3 % top-1 after INT8 PTQ. Which AIMET steps, in what order?</summary>
<p>Fold BN, CLE (+ bias correction), then AdaRound or Sequential MSE for weights, re-calibrate activations; if the gap remains above ~1 %, QAT starting from the PTQ encodings. Simulate with QuantizationSimModel matching the NPU’s scheme throughout.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| TensorRT Model Optimizer | NVIDIA | [github](https://github.com/NVIDIA/Model-Optimizer) | ModelOpt APIs |
| TensorRT-LLM | NVIDIA | [github](https://github.com/NVIDIA/TensorRT-LLM) | Serving engines |
| llm-compressor | vLLM project | [github](https://github.com/vllm-project/llm-compressor) | oneshot recipes |
| vLLM | vLLM project | [docs](https://docs.vllm.ai/) | Serving quantized checkpoints, speculative decoding |
| torchao | PyTorch | [github](https://github.com/pytorch/ao) | quantize_ configs |
| bitsandbytes | community | [github](https://github.com/bitsandbytes-foundation/bitsandbytes) | NF4, LLM.int8() |
| GPTQModel | community | [github](https://github.com/ModelCloud/GPTQModel) | GPTQ toolkit |
| AutoRound | Intel | [github](https://github.com/intel/auto-round) | Signed-gradient rounding |
| NNCF | Intel / OpenVINO | [github](https://github.com/openvinotoolkit/nncf) | PTQ, weight compression |
| Quark | AMD | [docs](https://quark.docs.amd.com/) | AMD quantization |
| AIMET | Qualcomm | [docs](https://quic.github.io/aimet-pages/) | Edge PTQ/QAT |
| coremltools | Apple | [docs](https://apple.github.io/coremltools/) | Palettization, Core ML |
| ExecuTorch | PyTorch | [docs](https://docs.pytorch.org/executorch/) | On-device runtime |
| ONNX Runtime quantization | Microsoft | [docs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | QDQ quantization |
| llama.cpp | ggml-org | [github](https://github.com/ggml-org/llama.cpp) | GGUF |
| Brevitas · FINN · hls4ml | AMD Research / community | [Brevitas](https://github.com/Xilinx/brevitas) · [FINN](https://github.com/Xilinx/finn) · [hls4ml](https://github.com/fastmachinelearning/hls4ml) | FPGA flows |

---

**Next:** [Chapter 22 — Evaluating & Debugging](22_evaluation_debugging.md) — how to know whether an optimized model is still the model you meant to ship, and how to find what broke when it is not.

[← Back to Contents](./README.md)
