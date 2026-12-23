/* ==========================================================================
   Model Optimization — the selector (home page and Technique Finder)
   What you have (model, kind, hardware, data, starting checkpoint) and what
   you want (bottlenecks, accuracy, bits) → an ordered plan with the reason
   for every step, the datatype it runs in, what to measure, and what to avoid.
   plan() is pure; tools/test_labs.js checks it over every combination.
   Uses window.MOAtlas (mo-atlas.js) and /assets/data/techniques.json.
   ========================================================================== */
(function (root) {
  'use strict';
  var A = root.MOAtlas ? root.MOAtlas.pure : (typeof require === 'function' ? require('./mo-atlas.js') : null);
  if (!A) return;
  var LV = A.DATA_LV;

  // --------------------------------------------------------- the questions
  // [key, question, options [value, label, hint], multi?, shown only when, short tag]
  var HAVE = [
    ['model', 'Model', [['llm', 'Dense LLM'], ['moe', 'MoE LLM'], ['vlm', 'Vision-language'], ['cnn', 'CNN'], ['vit', 'Vision transformer'], ['diff', 'Diffusion'], ['speech', 'Speech / audio']]],
    ['kind', 'Which CNN?', [['plain', 'ResNet-like', 'BatchNorm, ReLU'], ['dw', 'MobileNet-like', 'depthwise layers'], ['ln', 'ConvNeXt-like', 'LayerNorm, GELU'], ['det', 'Detector / segmenter', 'YOLO, U-Net']], false, function (q) { return q.model === 'cnn'; }],
    ['target', 'Hardware', [['blackwell', 'Blackwell GPU', 'B200 · B300 · RTX 50'], ['hopper', 'Hopper-class GPU', 'H100 · H200 · MI300'], ['gpu', 'Other GPU', 'RTX 30/40 · A100 · Jetson'], ['cpu', 'CPU / Apple silicon'], ['mobile', 'Phone or car NPU'], ['mcu', 'Microcontroller'], ['fpga', 'FPGA / dataflow'], ['asic', 'Custom ASIC']]],
    ['data', 'Data and compute', [['none', 'No data'], ['calib', 'Calibration set', '128–1024 samples'], ['finetune', 'Can fine-tune', 'GPU-days'], ['train', 'Can train', 'distillation at scale']]],
    ['start', 'Starting checkpoint', [['fp', 'FP32 / BF16'], ['native', 'Already FP8 / FP4', 'trained that way'], ['quant', 'Already quantized', 'INT8, INT4, GGUF'], ['lora', 'Base + adapter', 'LoRA not merged']]]
  ];
  var WANT = [
    ['goals', 'What hurts? Pick any', [['mem', 'Memory'], ['lat', 'Latency'], ['thr', 'Throughput / cost'], ['energy', 'Energy'], ['size', 'Download size'], ['train', 'Fine-tuning cost']], true],
    ['tol', 'Accuracy you can give up', [['strict', 'Almost none', '< 0.5 %'], ['normal', 'A little', '1–2 %'], ['loose', 'Size first', 'more']]],
    ['bits', 'Bits', [['auto', 'You decide'], ['8', '8-bit'], ['4', '4-bit'], ['3', '3-bit or lower']]]
  ];
  var ALL = HAVE.concat(WANT), DEF = { model: 'llm', kind: 'plain', target: 'blackwell', goals: ['thr'], data: 'calib', tol: 'normal', start: 'fp', bits: 'auto' };
  var PRESETS = [
    ['LLM on H100s', { model: 'llm', target: 'hopper', goals: ['thr'] }],
    ['LLM on one RTX 4090', { model: 'llm', target: 'gpu', goals: ['mem', 'lat'] }],
    ['MoE that does not fit', { model: 'moe', target: 'blackwell', goals: ['mem'] }],
    ['MobileNet on a phone NPU', { model: 'cnn', kind: 'dw', target: 'mobile', goals: ['lat', 'energy'] }],
    ['ResNet in 4-bit weights', { model: 'cnn', kind: 'plain', target: 'asic', goals: ['mem', 'energy'], bits: '4' }],
    ['YOLO on Jetson', { model: 'cnn', kind: 'det', target: 'gpu', goals: ['lat'], data: 'finetune' }],
    ['ViT at the edge', { model: 'vit', target: 'mobile', goals: ['lat'] }],
    ['Diffusion on RTX 50', { model: 'diff', target: 'blackwell', goals: ['lat', 'mem'] }],
    ['Tiny CNN on an MCU', { model: 'cnn', kind: 'dw', target: 'mcu', goals: ['mem', 'energy'], data: 'finetune' }]
  ];

  function clean(q) {
    var o = {}; q = q || {};
    ALL.forEach(function (d) {
      var ok = d[2].map(function (x) { return x[0]; }), v = q[d[0]];
      if (d[3]) { v = Array.isArray(v) ? v.filter(function (x) { return ok.indexOf(x) !== -1; }) : DEF[d[0]].slice(); o[d[0]] = v; }
      else o[d[0]] = ok.indexOf(v) !== -1 ? v : DEF[d[0]];
    });
    return o;
  }

  // --------------------------------------------------------- the datatype
  /** Which datatype the plan aims at: {id, name, w (effective bits per weight), why}. */
  function datatype(q) {
    var img = q.model === 'cnn' || q.model === 'vit', t = q.target, b = q.bits, nvidia = t === 'blackwell' || t === 'hopper' || t === 'gpu';
    var F = function (id, name, w, why) { return { id: id, name: name, w: w, base: img ? 32 : 16, why: why }; };
    if (img) {
      if (b === '3') return F('w3', t === 'fpga' ? 'W2A2–W3A3' : 'W2–W3 A4', 2.6, 'Needs hardware with sub-4-bit units, and usually QAT.');
      if (b === '4' || (b === 'auto' && t === 'fpga')) return F(t === 'fpga' ? 'w4a4' : 'w4a8', t === 'fpga' ? 'W4A4' : 'W4A8', 4.2, t === 'fpga' ? 'Lookup-table fabrics pay per bit, so every bit you drop is area you get back.' : 'INT4 weights halve memory traffic; INT8 activations keep the accuracy.');
      return F('w8a8', 'INT8 W8A8', 8.1, nvidia ? 'TensorRT has fused INT8 convolution kernels; FP4 tensor cores do not run convolutions.' : 'Every NPU, DSP and modern CPU has INT8 convolution kernels.');
    }
    if (b === '3') return F('w3', 'W2–W3 A16', 3, 'Only the weights: at 3 bits and below, activations stay in 16 bits (or FP8).');
    if (t === 'blackwell') return b === '8' ? F('fp8', 'FP8 W8A8', 8.02, 'The near-lossless step before FP4.') : F('fp4', 'NVFP4 W4A4', 4.5, 'Blackwell multiplies FP4 natively, so 4-bit saves both memory and math.');
    if (t === 'hopper') return b === '4' ? F('w4a8', 'W4A8 or W4A16', 4.25, 'Hopper has no 4-bit math. INT4 weights save memory, not multiplications.') : F('fp8', 'FP8 W8A8', 8.02, 'Hopper has FP8 tensor cores: twice the BF16 math rate and half the bytes.');
    if (t === 'cpu') return b === '8' ? F('w8a8', 'INT8 W8A8', 8.1, 'VNNI and AMX run INT8 dot products.') : F('w4a8', 'W4A8 (Q4_K_M)', 4.85, 'Decode is limited by memory bandwidth, so small weights are what makes it fast.');
    if (t === 'gpu') {
      if (b === '8' || (b === 'auto' && q.goals.length === 1 && q.goals[0] === 'thr')) return F('w8a8', 'INT8 W8A8', 8.1, 'At large batch the math is the bottleneck, and INT8 is the fastest math this GPU has.');
      return F('w4a16', 'W4A16', 4.25, 'At small batch, decode is limited by reading weights. Shrink those and leave activations alone.');
    }
    if (b === '8') return F('w8a8', 'INT8 W8A8', 8.1, 'The format every edge accelerator runs.');
    return F('w4a8', t === 'fpga' ? 'W4A4–W4A8' : 'W4A8', 4.25, 'INT4 weights fit the memory budget; INT8 activations match the multipliers.');
  }

  // --------------------------------------------------------- the plan
  // Pseudo-steps that are formats rather than techniques.
  var FORMATS = { fp8: { name: 'FP8 W8A8 (E4M3)', url: '/02_number_formats.html#fp8', stage: 6, needs: 'none' } };

  /** q → {q, dt, steps:[{t, b, why, opt}], watch:[…], facts:{…}}. Steps never need more data than the user has. */
  function plan(q0, cat) {
    var q = clean(q0), M = A.byId(cat), dt = datatype(q), S = [], W = [], have = LV[q.data];
    var g = function (x) { return q.goals.indexOf(x) !== -1; }, any = function () { return Array.prototype.some.call(arguments, g); };
    var img = q.model === 'cnn' || q.model === 'vit', lm = q.model === 'llm' || q.model === 'moe' || q.model === 'vlm', T = q.target;
    var strict = q.tol === 'strict', loose = q.tol === 'loose', kind = q.model === 'cnn' ? q.kind : '';
    var gpuish = T === 'blackwell' || T === 'hopper' || T === 'gpu', perTensor = T === 'mobile' || T === 'mcu' || T === 'asic';
    function add(id, why, o) {
      o = o || {};
      var rec = M[id] || FORMATS[id]; if (!rec) return;
      if (LV[rec.needs] > have && !o.given) return;                       // never plan what the user cannot afford
      if (rec.models && !fits(rec)) return;                               // nor what does not run there
      if (S.some(function (s) { return s.t === id; })) return;
      S.push({ t: id, b: o.b || rec.name, why: why, dt: o.dt || '', opt: !!o.opt, stage: rec.stage, k: S.length });
    }

    var fits = function (r) { var on = function (l, v) { return l.indexOf('any') !== -1 || l.indexOf(v) !== -1; }; return on(r.models, q.model) && on(r.targets, T); };
    if (T === 'mcu' && q.model !== 'cnn' && q.model !== 'speech') return { q: q, dt: dt, steps: [], watch: ['Microcontrollers have a few hundred kilobytes of RAM. This kind of model does not fit; consider a phone NPU or a CPU, or distil the task into a small CNN.'], shrink: 1 };

    // --- the checkpoint you start from
    if (q.start === 'lora') add('lora', 'Merge the adapter into the original FP weights before anything else. Merged into 4-bit weights, most of it is rounded away.', { b: 'Merge the adapter', dt: 'BF16', given: true });
    if (q.start === 'quant') W.push('Go back to the FP32/BF16 checkpoint if you can. Re-quantizing a quantized model rounds twice, and the error of the first rounding stays.');
    var native = q.start === 'native' && !img;
    if (q.start === 'native') W.push(img ? 'CNNs are rarely trained in FP8. If yours was trained with fake-quant, export its scales instead of recalibrating.' : 'A model trained in FP8 or FP4 is already at its native precision. Serve it as it is; quantize only the parts still in BF16, and the KV cache.');

    // --- fine-tuning is the request
    if (g('train') && !img) {
      if (q.model === 'llm' || q.model === 'vlm') add('qlora', 'A 4-bit base with BF16 adapters: 70B models fit on one 48–80 GB GPU.', { dt: 'NF4 base' });
      else add('lora', 'Train only low-rank adapters; the base stays frozen, so no optimizer state for it.', { dt: 'BF16' });
    } else if (g('train')) add('lora', 'Adapters on convolutions work too: a k×k convolution to r channels, then a 1×1.', { dt: 'FP32 or BF16', opt: true });

    // --- make it structurally smaller
    if (!native && q.model === 'moe' && any('mem', 'size') && !strict) add('expertprune', 'Experts are most of the parameters, and many are rarely routed to. Prune them on the domains you will serve.', { dt: 'BF16' });
    if (q.model === 'llm' || q.model === 'vlm') {
      if (have >= 3 && any('lat', 'thr', 'mem', 'energy') && !strict) {
        add('llmstruct', 'You can afford a training run, so remove width first. It multiplies with everything that follows.', { dt: 'BF16' });
        add('kdlogit', 'Recover with the original model as teacher, before any quantization.', { dt: 'BF16' });
      }
    }
    if (img && any('lat', 'mem', 'energy', 'size') && !(strict && have < 3)) {
      if (q.model === 'cnn' && have >= 3 && T === 'fpga') add('qarep', 'If you can choose the architecture: a plain stack of 3×3 that still quantizes.', { opt: true, dt: 'FP32' });
      else if (q.model === 'cnn' && have >= 3 && T === 'mcu') add('nas', 'Search under peak SRAM, not only multiplications.', { opt: true, dt: 'INT8 latency table' });
      add('depgraph', kind === 'plain' ? 'Shortcuts tie channels together, so prune whole dependency groups.' : 'Prune whole dependency groups: shortcuts, concats and depthwise layers tie channels together.', { dt: 'FP32' });
      add(kind === 'det' ? 'densekd' : 'kdlogit', kind === 'det' ? 'Recover with the original detector as teacher, weighted toward foreground.' : 'Recover with the original network as teacher.', { dt: 'FP32' });
    }
    if (q.model === 'diff') {
      if (have >= 3 && any('lat', 'thr', 'energy')) add('stepkd', 'Cut the number of steps first. It is the largest factor you have, and it multiplies with bits.', { dt: 'BF16' });
      else if (any('lat', 'thr', 'energy')) add('featcache', 'No training needed: reuse deep features between neighbouring steps.', { dt: 'any' });
    }
    if ((q.model === 'vit' || q.model === 'vlm') && any('lat', 'thr', 'energy')) add('tome', q.model === 'vlm' ? 'Merge redundant image tokens before the language model sees them.' : 'Fewer tokens means less work in every layer, without training.', { dt: 'any' });

    // --- quantize
    if (native) {
      // nothing to do: handled below by KV and runtime steps
    } else if (q.model === 'cnn') cnn(); else if (q.model === 'vit') vit(); else if (q.model === 'diff') diff(); else if (q.model === 'speech') speech(); else llm();

    function cnn() {
      if (kind !== 'ln') add('bnfold', 'The deployed weight is the folded one. Calibrate anything else and you calibrate a tensor that will never exist.', { dt: 'FP32' });
      else W.push('LayerNorm and GELU mean there is no BatchNorm to fold, and CLE does not apply across GELU. Treat this network like a vision transformer: watch activation outliers.');
      if (perTensor && kind !== 'ln') add('cle', kind === 'dw' ? 'Depthwise channels differ in range by a factor of 100 or more. Equalize them, or per-tensor INT8 rounds the small ones to zero.' : 'Free, needs no data, and helps wherever the NPU has only per-tensor scales.', { dt: 'FP32' });
      if (dt.id === 'w8a8') {
        if (have >= 1) add(T === 'gpu' || T === 'hopper' || T === 'blackwell' ? 'kl' : 'pct', 'Static activation ranges from a few hundred images.', { dt: 'A8' });
        else add('dfq', 'BatchNorm statistics replace the calibration set: equalize, absorb bias, correct analytically.', { dt: 'W8A8' });
        add('bc', 'Rounding shifts channel means and post-ReLU inputs never average it out. The cheapest fix there is.', { dt: 'W8A8' });
        if (strict || kind === 'dw') add('adaround', 'Learned rounding wins back the last tenths on depthwise layers.', { dt: 'W8', opt: !strict });
      } else {
        if (have === 0) add('zsq', 'Synthesise images that match the BatchNorm statistics, then calibrate and reconstruct on them.', { dt: dt.name });
        if (dt.id === 'w3') { add('brecq', 'Below 4 bits, reconstruct whole residual blocks instead of single layers.', { dt: dt.name }); add('qdrop', 'Randomly drop activation quantization while you reconstruct, so the result survives real inputs.', { dt: dt.name }); }
        else {
          add('gptq', 'The LLM method on unfolded convolutions: seconds per layer, no gradients, and nothing beat it at 4 bits in our tests.', { dt: 'W4', b: 'GPTQ on unfolded convolutions' });
          add('pct', 'Static activation ranges, calibrated after the weights are final.', { dt: dt.id === 'w4a4' ? 'A4' : 'A8' });
          add('bc', 'Removes what is left of the mean shift.', { dt: dt.name });
        }
        add('hawq', kind === 'dw' ? 'Keep depthwise, first and last layers at 8 bits. That is where low-bit MobileNets break.' : 'Keep the first and last layers at 8 bits and let sensitivity decide the rest.', { dt: 'W4/W8 mix' });
      }
      if (have >= 2 && (dt.id !== 'w8a8' || strict || T === 'fpga' || T === 'mcu')) {
        add(dt.id === 'w8a8' ? 'qat' : 'lsq', 'Start from the PTQ scales and fine-tune a few epochs.', { dt: dt.name, opt: dt.id === 'w8a8' });
        if (kind === 'dw' && dt.id !== 'w8a8') add('dampen', 'Depthwise weights oscillate between two levels during low-bit QAT. Freeze or damp them.', { dt: dt.name });
        if (T === 'fpga') add('a2q', 'Bound the accumulator width as well: on an FPGA the adders cost area too.', { dt: 'P ≤ 16 bits', opt: true });
      }
    }
    function vit() {
      if (dt.id === 'w8a8') add('pct', 'Per-channel INT8 weights with clipped per-tensor activations.', { dt: 'W8A8' });
      else if (dt.id === 'w3') { add('gptaq', 'Built for exactly this: 2–3-bit weights with quantized inputs.', { dt: 'W2–W3' }); add('qdrop', 'Makes the reconstruction robust to activation noise.', { dt: dt.name }); }
      else add('gptq', 'Every layer is already linear, so GPTQ applies unchanged.', { dt: 'W4' });
      add('vitptq', 'Per-channel LayerNorm outputs and log-scaled softmax: the two places where ViTs break.', { dt: dt.name, opt: dt.id === 'w8a8' });
      if (have === 0) { add('mse', 'Without data you can still search weight scales. Use dynamic activation ranges.', { dt: 'W8, dynamic A8' }); W.push('Vision transformers have no BatchNorm statistics, so BatchNorm-based data-free methods do not apply.'); }
      if (have >= 2 && (dt.id !== 'w8a8' || strict)) add('lsq', 'Fine-tune with learned step sizes, distilling from the FP model.', { dt: dt.name });
    }
    function diff() {
      if (have >= 1) {
        add('lrquant', 'A small 16-bit low-rank branch absorbs the outliers; the rest runs in 4 bits.', { dt: dt.id === 'fp4' ? 'NVFP4 W4A4 + 16-bit branch' : 'INT4 + 16-bit branch', b: 'SVDQuant' });
        if (gpuish) add('fusion', 'Fuse the low-rank branch with the 4-bit kernel, or it eats the speed-up.', { dt: 'any' });
      } else { add('fp8', 'FP8 needs no calibration data.', { dt: 'FP8' }); }
      W.push('Calibrate across time steps. Activation ranges at step 1 and step 30 differ by several times.');
    }
    function speech() {
      add('pct', 'Clip activations; spectrogram inputs have long tails.', { dt: 'A8' });
      if (dt.id === 'w8a8' || dt.id === 'fp8') add('adaround', 'Learned rounding for the encoder.', { dt: 'W8', opt: !strict }); else add('obq', 'Hessian rounding for the encoder’s linear and convolution layers.', { dt: 'W4' });
      if (have === 0) add('mse', 'Weight-only scales need no data.', { dt: 'W8 or W4' });
      if (have >= 2) add('qat', 'Fine-tune with fake-quant if word error rate moves.', { dt: dt.name, opt: !strict });
    }
    function llm() {
      if (dt.id === 'fp4') {
        if (have >= 1) { add('fp4wa', 'Weights and activations of every linear layer. Keep lm_head, routers and attention matmuls in FP8 or BF16 at first.', { dt: 'NVFP4 W4A4' }); add('mse', 'Search the FP8 block scales instead of taking the maximum. The cheapest accuracy you can buy.', { dt: 'scale per 16' }); if (strict) add('autoq', 'Leave the few most sensitive layers in FP8.', { dt: 'NVFP4 / FP8 mix' }); }
        else { add('fp8', 'FP8 with dynamic activation scales needs no data. NVFP4 is worth collecting 128 samples for.', { dt: 'FP8 W8A8' }); }
      } else if (dt.id === 'fp8') { add('fp8', 'Per-channel weight scales, dynamic per-token activation scales. Usually no measurable loss.', { dt: 'FP8 W8A8' }); }
      else if (dt.id === 'w8a8') { add('smooth', 'Move activation outliers into the weights so that INT8 activations work.', { dt: 'W8A8' }); if (have === 0) add('mse', 'Weight scales need no data; use dynamic activation scales.', { dt: 'W8, dynamic A8' }); }
      else if (dt.id === 'w3') {
        if (have === 0) add(T === 'cpu' ? 'gguf' : 'hqq', 'Works without data, but 3 bits without calibration costs noticeable quality.', { dt: 'W3' });
        else if (T === 'cpu') add('gguf', 'Use an importance matrix: below 4 bits it matters more than the quantization type.', { dt: 'Q3_K / IQ3' });
        else { add('autoround', 'Learned rounding and clip ranges: at 3 bits it keeps more than GPTQ or AWQ.', { dt: 'W3A16' }); }
        if (have >= 3) add('paretoq', 'With a training budget, QAT beats every post-training method here.', { dt: 'W2–W3' }); else if (have >= 2) add('llmqat', 'Block-wise QAT (EfficientQAT) on one GPU.', { dt: 'W2–W3' });
      } else if (T === 'cpu') add('gguf', 'K-quants with one mix per tensor type. Add an importance matrix if you have text from your domain.', { dt: 'Q4_K_M' });
      else if (have === 0) add('hqq', 'Calibration-free 4-bit weights in minutes.', { dt: 'W4A16' });
      else if (T === 'mobile') { add('seqmse', 'Grid-search each channel’s weight scale against the layer output.', { dt: 'W4A16 / W4A8' }); add('spin', 'If INT4 activations are the goal, learned rotations first.', { dt: 'W4A8', opt: true }); }
      else if (T === 'asic' || T === 'fpga') { add('quarot', 'Rotations flatten outliers, so plain integers are enough.', { dt: 'W4A8 / W4A4' }); add('gptq', 'Then round the rotated weights with error feedback.', { dt: 'W4' }); }
      else if (g('lat') && !strict) add('awq', 'Scales protect the loud channels. Quick to run, and every GPU server has kernels for it.', { dt: 'W4A16' });
      else add('gptq', 'Column-by-column rounding with error feedback. The safest 4-bit weights.', { dt: T === 'hopper' ? 'W4A16, or W4A8 with FP8 activations' : 'W4A16' });
      if (have >= 2 && dt.id !== 'fp8' && dt.id !== 'w3') add('qad', strict ? 'Train the quantized model to match the BF16 model’s output distribution.' : 'Only if the measured gap is above 1 %.', { dt: dt.name, opt: !strict });
    }

    if (!native && !S.some(function (s) { return s.stage === 6 || s.stage === 7; })) add('mse', 'Search one weight scale per channel. It works for any model on any target, and gives you a baseline to beat.', { dt: dt.name });

    // --- everything around the weights
    if (lm && any('mem', 'thr', 'lat')) add('kvq', 'Long contexts are limited by the KV cache, not the weights. FP8 or INT8 is almost free.', { dt: T === 'cpu' ? 'Q8_0 KV' : T === 'blackwell' || T === 'hopper' ? 'FP8 KV' : 'INT8 KV' });
    if (lm && g('lat')) { if (have >= 2) add('specdec', 'Train the drafter against the quantized model you will serve.', { dt: 'follows the target model' }); else W.push('Speculative decoding also cuts latency without changing the output. It needs a drafter: use a published one for your model, or a smaller model with the same tokenizer.'); }
    if (g('size') && (T === 'mobile' || T === 'cpu') && !lm && dt.id !== 'w3') add('palett', 'Codebook indices compress further on disk, and entropy coding shrinks the download again.', { dt: '4–6-bit indices', opt: true });
    if (q.model === 'cnn' && T === 'cpu' && (kind === 'plain' || kind === 'det') && g('lat')) add('winograd', 'Your runtime can replace 3×3 convolutions. Use the F(2×2) variant with INT8.', { dt: 'INT8 or FP16', opt: true });
    if (T === 'mcu') { if (q.model === 'cnn') add('patchinf', 'If peak SRAM is still over budget, run the first stage in patches.', { dt: 'INT8', opt: true }); add('memplan', 'Peak RAM is set by the largest tensors alive at once. Plan the arena.', { dt: 'INT8' }); }
    if (T === 'mobile') add('partition', 'Find operators the NPU cannot run. One CPU fallback can cost more than quantization saves.', { dt: 'any' });
    if (T === 'fpga' && (q.model === 'cnn' || q.model === 'llm')) add('dataflow', 'Give every layer its own engine and balance their speeds.', { dt: 'per layer' });
    if (T === 'asic') add('npusched', 'Tile layers to fit the on-chip buffer; order tiles to reuse data.', { dt: 'any' });
    if (gpuish && !lm && q.model !== 'diff') add('fusion', 'Let TensorRT fuse convolution, normalisation, activation and requantization into one kernel.', { dt: 'any' });
    if ((T === 'blackwell' || T === 'hopper') && q.bits !== '8' && img) W.push('Datacenter FP8/FP4 math units run matrix products, not convolutions. For image models on these GPUs, INT8 through TensorRT is the practical path.');
    if (q.model === 'cnn' && dt.id === 'w4a8' && (T === 'gpu' || T === 'cpu' || T === 'hopper' || T === 'blackwell')) W.push('Few GPU or CPU runtimes have packed 4-bit convolution kernels. You will save disk and memory; check that you also save time.');
    if (have === 0 && dt.id !== 'fp8' && dt.id !== 'w8a8') W.push('Without data, 8 bits is safe and 4 bits is a compromise. Even 128 unlabelled samples change that.');

    if (!S.length) add('fusion', 'The weights are done. Check in a profiler that your runtime has fused kernels for this format.', { dt: 'as trained' });

    // --- order, then drop clashes (keep the earlier decision)
    S = S.filter(function (s) { return !S.some(function (o) { return o.k < s.k && M[s.t] && M[o.t] && ((M[s.t].clashes_with || []).indexOf(o.t) !== -1 || (M[o.t].clashes_with || []).indexOf(s.t) !== -1); }); });
    S.sort(function (a, b) { return (a.t === 'lora' && q.start === 'lora' ? -1 : a.stage) - (b.t === 'lora' && q.start === 'lora' ? -1 : b.stage) || a.k - b.k; });
    var kept = native ? 1 : dt.base / dt.w;
    if (have === 0 && dt.id === 'fp4') { dt = { id: 'fp8', name: 'FP8 W8A8', w: 8.02, base: 16, why: 'FP8 needs no calibration data. With 128 samples, move to NVFP4.' }; if (!native) kept = dt.base / dt.w; }
    if (native) dt = { id: 'native', name: 'As trained', w: 8, base: 8, why: 'The checkpoint is already in FP8 or FP4. Rounding it again only adds error.' };
    return { q: q, dt: dt, steps: S, watch: W, shrink: kept };
  }

  // --------------------------------------------------------- share links
  function encode(q) { return ALL.map(function (d) { return d[0] + '=' + (d[3] ? q[d[0]].join('.') : q[d[0]]); }).join('&'); }
  function decode(s) { var q = {}; String(s || '').replace(/^[#?]/, '').split('&').forEach(function (p) { var kv = p.split('='); if (kv[1] != null) q[kv[0]] = kv[0] === 'goals' ? kv[1].split('.').filter(Boolean) : kv[1]; }); return q.model ? clean(q) : null; }

  var Pure = { plan: plan, clean: clean, datatype: datatype, encode: encode, decode: decode, HAVE: HAVE, WANT: WANT, PRESETS: PRESETS, FORMATS: FORMATS };
  if (typeof module !== 'undefined' && module.exports) { module.exports = Pure; return; }

  // ---------------------------------------------------------------- DOM
  var doc = root.document, U = root.MOAtlas, h = U.h, MO = root.MO || { base: '' };
  var MNAME = { hopper: 'Hopper-class GPU', blackwell: 'Blackwell', gpu: 'this GPU', cpu: 'CPU', mobile: 'NPU', mcu: 'microcontroller', fpga: 'FPGA', asic: 'ASIC' };
  function init() {
    var box = doc.getElementById('finder'); if (!box) return;
    var home = box.getAttribute('data-mode') === 'home';
    var st = decode(root.location.hash) || clean(U.store('mo-finder', null) || DEF);
    box.innerHTML = '';
    var pre = doc.createElement('div'); pre.className = 'fd-pre'; pre.setAttribute('role', 'group'); pre.setAttribute('aria-label', 'Examples');
    pre.innerHTML = '<span>Try</span>' + PRESETS.map(function (p, i) { return '<button type="button" class="pill" data-p="' + i + '">' + h(p[0]) + '</button>'; }).join('');
    var form = doc.createElement('div'); form.className = 'fd-form';
    form.innerHTML = [['have', 'What you have', HAVE], ['want', 'What you want', WANT]].map(function (s) {
      return '<section class="fd-side fd-' + s[0] + '"><h3>' + s[1] + '</h3>' + s[2].map(function (d) {
        return '<div class="fd-q" data-q="' + d[0] + '"><div class="fd-l" id="fd-' + d[0] + '">' + h(d[1]) + '</div><div class="opts" role="group" aria-labelledby="fd-' + d[0] + '">' + d[2].map(function (o) {
          return '<button type="button" class="opt" data-k="' + d[0] + '" data-v="' + o[0] + '">' + h(o[1]) + (o[2] ? '<small>' + h(o[2]) + '</small>' : '') + '</button>';
        }).join('') + '</div></div>';
      }).join('') + '</section>';
    }).join('');
    var res = doc.createElement('div'); res.className = 'fd-res'; res.setAttribute('aria-live', 'polite');
    box.appendChild(pre); box.appendChild(form); box.appendChild(res);

    function paint() {
      Array.prototype.forEach.call(form.querySelectorAll('.opt'), function (b) { var k = b.getAttribute('data-k'), v = b.getAttribute('data-v'); b.setAttribute('aria-pressed', String(k === 'goals' ? st.goals.indexOf(v) !== -1 : st[k] === v)); });
      ALL.forEach(function (d) { if (d[4]) form.querySelector('[data-q="' + d[0] + '"]').hidden = !d[4](st); });
      Array.prototype.forEach.call(pre.querySelectorAll('.pill'), function (b) { var p = clean(Object.assign({}, DEF, PRESETS[+b.getAttribute('data-p')][1])); b.setAttribute('aria-pressed', String(encode(p) === encode(st))); });
    }
    form.addEventListener('click', function (e) {
      var b = e.target.closest('.opt'); if (!b) return; var k = b.getAttribute('data-k'), v = b.getAttribute('data-v');
      if (k === 'goals') { var i = st.goals.indexOf(v); if (i === -1) st.goals.push(v); else st.goals.splice(i, 1); } else st[k] = v;
      go();
    });
    pre.addEventListener('click', function (e) { var b = e.target.closest('[data-p]'); if (!b) return; st = clean(Object.assign({}, DEF, PRESETS[+b.getAttribute('data-p')][1])); go(); });
    function go() { U.save('mo-finder', st); if (!home && root.history.replaceState) root.history.replaceState(null, '', '#' + encode(st)); paint(); run(); }

    function run() {
      U.cat().then(function (C) {
        var P = plan(st, C), M = A.byId(C), fams = {}; C.families.forEach(function (f) { fams[f.id] = f; });
        var must = P.steps.filter(function (s) { return !s.opt; }).length;
        var href = function (s) { var o = M[s.t]; return o ? U.link(o) : MO.base + FORMATS[s.t].url; };
        var html = '<div class="fd-sum"><div class="fd-dt"><span>Aim for</span><b>' + h(P.dt.name) + '</b><p>' + h(P.dt.why) + '</p></div>' +
          '<div class="fd-num"><b>' + (P.shrink > 1.05 ? P.shrink.toFixed(1) + '×' : '—') + '</b><span>' + (P.shrink > 1.05 ? 'smaller quantized weights than ' + (P.dt.base === 32 ? 'FP32' : 'BF16') : 'weights stay as they are') + '</span></div>' +
          '<div class="fd-num"><b>' + must + '</b><span>step' + (must === 1 ? '' : 's') + (P.steps.length > must ? ', plus ' + (P.steps.length - must) + ' optional' : '') + '</span></div></div>';
        html += '<h3 class="fd-h">Your plan, in order</h3>';
        if (!P.steps.length) html += '<p class="lab-note">Nothing here fits that combination. Pick another bottleneck, or allow more data.</p>';
        html += '<ol class="fd-plan">' + P.steps.map(function (s) {
          var o = M[s.t], f = o ? fams[o.family].b : 'b1';
          return '<li class="' + f + (s.opt ? ' opt-step' : '') + '"><div class="fd-st"><span class="fd-stage">' + h(A.STAGES[s.stage]) + '</span>' + (s.opt ? '<span class="fd-opt">optional</span>' : '') + '</div><div class="fd-body"><b><a href="' + href(s) + '">' + h(s.b) + '</a></b><p>' + h(s.why) + '</p></div>' + (s.dt ? '<span class="fd-tag">' + h(s.dt) + '</span>' : '') + '</li>';
        }).join('') + '</ol>';
        html += '<p class="fd-gate"><b>Measure before you add more.</b> After the quantize step, compare with the original model: KL divergence and your own task metric. If the gap is within budget, skip whatever is marked optional. <a href="' + MO.base + '/22_evaluation_debugging.html">How to measure →</a></p>';
        var notes = P.watch.concat(tnotes(P.q));
        if (notes.length) html += '<h3 class="fd-h">Watch out for</h3><ul class="warnlist">' + notes.slice(0, home ? 3 : 9).map(function (m) { return '<li class="info">' + h(m) + '</li>'; }).join('') + '</ul>';
        var recs = A.matchRecipes(P.q, C);
        html += '<div class="fd-act"><button class="btn primary" type="button" data-a="stack">Send to the stack builder</button><button class="btn" type="button" data-a="link">Copy link</button><button class="btn" type="button" data-a="text">Copy as text</button>' + (home ? '<a class="btn" href="' + MO.base + '/finder.html#' + encode(P.q) + '">Ranked list and recipes →</a>' : '') + '</div>';
        if (!home) html += more(P, C, M, fams, recs);
        res.innerHTML = html; if (window.MOMath) window.MOMath.scripts(res);
        res.onclick = function (e) {
          var b = e.target.closest('[data-a]'); if (!b) return; var a = b.getAttribute('data-a');
          if (a === 'stack') { U.setStack(P.steps.map(function (s) { return s.t; }).filter(function (i) { return M[i]; })); b.innerHTML = '✓ Sent. It is in Chapter 20'; root.setTimeout(function () { root.location.href = MO.base + '/20_stacking.html#build-and-check-your-own-stack'; }, 500); }
          var txt = a === 'link' ? root.location.origin + MO.base + '/finder.html#' + encode(P.q) : a === 'text' ? astext(P) : '';
          if (txt) { if (root.navigator.clipboard) root.navigator.clipboard.writeText(txt); b.textContent = 'Copied'; }
        };
      });
    }
    function tnotes(q) { if (q.model === 'cnn' || q.model === 'vit') { if (['hopper', 'blackwell', 'gpu', 'cpu'].indexOf(q.target) !== -1) return []; } if ((q.target === 'gpu' || q.target === 'hopper') && q.model === 'diff') return []; return A.TARGET_NOTES[q.target] || []; }
    function astext(P) { return 'Plan — ' + P.q.model + ' on ' + MNAME[P.q.target] + ', aiming for ' + P.dt.name + '\n' + P.steps.map(function (s, i) { return (i + 1) + '. ' + s.b + (s.dt ? ' [' + s.dt + ']' : '') + (s.opt ? ' (optional)' : '') + ' — ' + s.why; }).join('\n') + (P.watch.length ? '\nWatch: ' + P.watch.join(' ') : ''); }
    function more(P, C, M, fams, recs) {
      var r = A.rank(P.q, C), html = '';
      if (recs.length) {
        var rc = recs[0];
        html += '<h3 class="fd-h">The closest shipped recipe</h3><div class="recipe-wrap"><div class="recipe-head"><b>' + h(rc.title) + '</b><span>' + h(rc.when) + '</span></div><ol class="recipe">' + rc.steps.map(function (s) { var o = M[s.t]; return '<li><b>' + (o ? '<a href="' + U.link(o) + '">' + h(s.b || o.name) + '</a>' : h(s.b)) + '</b>' + h(s.d) + '</li>'; }).join('') + '</ol><p class="recipe-note"><strong>Expect:</strong> ' + h(rc.expect) + (rc.watch ? ' <strong>Watch:</strong> ' + h(rc.watch) : '') + ' <a href="' + MO.base + '/20_stacking.html#r-' + rc.id + '">Why this order →</a></p></div>';
        if (recs[1]) html += '<p class="lab-note">Also relevant: ' + recs.slice(1, 4).map(function (x) { return '<a href="' + MO.base + '/20_stacking.html#r-' + x.id + '">' + h(x.title) + '</a>'; }).join(' · ') + '.</p>';
      }
      html += '<h3 class="fd-h">Everything that fits, ranked <small class="lab-note">(' + r.top.length + ' techniques)</small></h3><ol class="rank">' + r.top.slice(0, 14).map(function (x) { var t = x.t, f = fams[t.family] || {}; return '<li class="' + (f.b || '') + '"><span class="rk-s">' + h(t.symbol) + '</span><span class="rk-t"><b><a href="' + U.link(t) + '">' + h(t.name) + '</a></b><span>' + h(t.what) + '</span></span><span class="rk-why">' + h(t.designed_for) + '<br>' + h(x.why) + '<br>risk ' + U.lvl(t.risk, true) + '</span></li>'; }).join('') + '</ol>';
      if (r.stretch.length) html += '<h3 class="fd-h">If you could afford more data or compute</h3><p class="lab-note">' + r.stretch.slice(0, 8).map(function (x) { return '<a href="' + U.link(x.t) + '">' + h(x.t.name) + '</a> (' + U.NEEDS[x.t.needs].toLowerCase() + ')'; }).join(' · ') + '</p>';
      return html;
    }
    root.addEventListener('hashchange', function () { var d = decode(root.location.hash); if (d) { st = d; paint(); run(); } });
    paint(); run();
  }
  if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', init); else init();
})(typeof window !== 'undefined' ? window : this);
