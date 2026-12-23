/* Labs for chapters 6, 9, 10, 12, 14 to 18 and 20 to 24. Same two layers as mo-labs.js: pure functions first
   (tested by tools/test_labs.js), then renderers registered in window.MOLabs. Load this file before mo-labs.js,
   which mounts them; the renderers use its helpers (window.MOKit) when they run. */
(function (root) {
  'use strict';
  var Q = {};

  // ch 6: equalize by a share a of the full step; r1·r2 per channel never changes
  Q.cle = function (spread, a) {
    var n = 8, r1 = [], r2 = [], i, ord = [5, 1, 7, 3, 0, 6, 2, 4];
    for (i = 0; i < n; i++) { r1.push(Math.pow(spread, -ord[i] / (n - 1))); r2.push(0.4 + 0.6 * ((i * 5) % n) / (n - 1)); }
    var e1 = [], e2 = []; for (i = 0; i < n; i++) { var s = Math.pow(r1[i] / r2[i], a / 2); e1.push(r1[i] / s); e2.push(r2[i] * s); }
    function lev(r) { var m = Math.max.apply(null, r); return r.map(function (x) { return 127 * x / m; }); }
    return { r1: r1, r2: r2, e1: e1, e2: e2, l1: lev(e1), l2: lev(e2), l0: lev(r1), prod: r1.map(function (x, k) { return x * r2[k] - e1[k] * e2[k]; }) };
  };

  // ch 9: the four layers of the chapter; loss at 3 bits as measured there, a factor 4 per bit
  Q.MIX = { n: [8192, 65536, 32768, 1280], d3: [0.00492, 0.00005, 0.00022, 0.00325] };
  Q.mixLoss = function (b) { return b.reduce(function (s, x, i) { return s + Q.MIX.d3[i] * Math.pow(4, 3 - x); }, 0); };
  Q.mixAvg = function (b) { var t = 0, w = 0; b.forEach(function (x, i) { t += x * Q.MIX.n[i]; w += Q.MIX.n[i]; }); return t / w; };
  Q.mixBest = function (avg) { var B = [2, 3, 4, 8], best = null; B.forEach(function (p) { B.forEach(function (q) { B.forEach(function (r) { B.forEach(function (s) { var b = [p, q, r, s]; if (Q.mixAvg(b) <= avg + 1e-9) { var l = Q.mixLoss(b); if (!best || l < best.l) best = { b: b, l: l }; } }); }); }); }); return best; };

  // ch 10: one weight, loss ½(q(w) − t)², straight-through gradient, optional pull to the grid point
  Q.ste = function (t, step, lr, damp, n) {
    var w = 0.9, W = [], V = []; for (var i = 0; i < n; i++) { var q = Math.round(w / step) * step; W.push(w); V.push(q); w -= lr * ((q - t) + damp * (w - q)); }
    var h = Math.floor(n / 2), fl = 0; for (i = h + 1; i < n; i++) if (V[i] !== V[i - 1]) fl++;
    return { w: W, q: V, flips: fl, last: V[n - 1], late: n - h - 1 };
  };

  // ch 12: gigabytes to fine-tune, the formula printed in the chapter
  Q.ftMem = function (P, mode, r) { if (mode === 'full') return { base: P * 4, opt: P * 12 }; var l = P * 0.004 * r / 16; return { base: P * (mode === 'lora' ? 2 : (4 + 8 / 64 + 32 / (64 * 256)) / 8), opt: l * 16 }; };

  // ch 14: twelve weights and how strong their inputs are (independent inputs, so squared errors add up)
  Q.CR = { w: [0.92, -0.08, 0.35, 0.61, -0.12, 0.74, 0.22, -0.48, 0.05, 0.30, -0.83, 0.15], a: [0.10, 6.0, 1.0, 0.25, 4.2, 1.3, 0.6, 0.9, 1.6, 2.4, 0.18, 0.8] };
  Q.prune = function (crit, k) {
    var s = Q.CR.w.map(function (w, i) { return Math.abs(w) * (crit === 'mag' ? 1 : Q.CR.a[i]); }), cut = s.map(function (x, i) { return [x, i]; }).sort(function (p, q) { return p[0] - q[0]; }).slice(0, k).map(function (p) { return p[1]; });
    var tot = 0, e = 0; Q.CR.w.forEach(function (w, i) { var c = w * w * Q.CR.a[i] * Q.CR.a[i]; tot += c; if (cut.indexOf(i) >= 0) e += c; });
    return { s: s, cut: cut, err: e / tot };
  };

  // ch 15: singular values of a picture by Jacobi rotations on AᵀA, and its best rank-k copy
  Q.pic = function (kind, n) {
    var A = [], s = 7; function r() { s = (s * 16807) % 2147483647; return s / 2147483647; }
    for (var i = 0; i < n; i++) { var row = []; for (var j = 0; j < n; j++) {
      var x = (j - n / 2 + .5) / (n / 2), y = (i - n / 2 + .5) / (n / 2), v;
      if (kind === 'plaid') v = 0.5 + 0.25 * Math.sin(j * 0.9) + 0.25 * Math.cos(i * 0.7);
      else if (kind === 'face') { var d = Math.sqrt(x * x + y * y); v = d < 0.92 ? 0.85 : 0.1; if (Math.hypot(x - .35, y + .25) < .14 || Math.hypot(x + .35, y + .25) < .14) v = 0; if (d < 0.66 && d > 0.5 && y > 0.18) v = 0; }
      else v = r(); row.push(v); } A.push(row); }
    return A;
  };
  Q.svd = function (A) {
    var n = A.length, S = [], V = [], i, j, k; for (i = 0; i < n; i++) { S.push([]); V.push([]); for (j = 0; j < n; j++) { var t = 0; for (k = 0; k < n; k++) t += A[k][i] * A[k][j]; S[i].push(t); V[i].push(i === j ? 1 : 0); } }
    for (var sw = 0; sw < 14; sw++) for (var p = 0; p < n; p++) for (var q = p + 1; q < n; q++) {
      if (Math.abs(S[p][q]) < 1e-12) continue; var th = (S[q][q] - S[p][p]) / (2 * S[p][q]), tt = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(tt * tt + 1), sn = tt * c;
      for (k = 0; k < n; k++) { var a = S[k][p], b = S[k][q]; S[k][p] = c * a - sn * b; S[k][q] = sn * a + c * b; }
      for (k = 0; k < n; k++) { a = S[p][k]; b = S[q][k]; S[p][k] = c * a - sn * b; S[q][k] = sn * a + c * b; }
      for (k = 0; k < n; k++) { a = V[k][p]; b = V[k][q]; V[k][p] = c * a - sn * b; V[k][q] = sn * a + c * b; } }
    var o = []; for (i = 0; i < n; i++) o.push(i); o.sort(function (x, y) { return S[y][y] - S[x][x]; });
    return { s: o.map(function (x) { return Math.sqrt(Math.max(0, S[x][x])); }), v: o.map(function (x) { return V.map(function (r) { return r[x]; }); }) };
  };
  Q.lowrank = function (A, d, k) { return A.map(function (row) { var out = row.map(function () { return 0; }); for (var c = 0; c < k; c++) { var t = 0; row.forEach(function (x, j) { t += x * d.v[c][j]; }); d.v[c].forEach(function (x, j) { out[j] += t * x; }); } return out; }); };
  Q.lrErr = function (d, k) { var a = 0, b = 0; d.s.forEach(function (x, i) { a += x * x; if (i >= k) b += x * x; }); return Math.sqrt(b / a); };

  // ch 16: three branches become one 3×3 kernel (BatchNorm already folded in)
  Q.K3 = { edge: [[1, 0, -1], [2, 0, -2], [1, 0, -1]], blur: [[1, 2, 1], [2, 4, 2], [1, 2, 1]], sharp: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] };
  Q.fuse = function (k, one, id) { return Q.K3[k].map(function (r, i) { return r.map(function (v, j) { return v + (i === 1 && j === 1 ? one + (id ? 1 : 0) : 0); }); }); };
  Q.conv1 = function (p, k) { var s = 0; k.forEach(function (r, i) { r.forEach(function (v, j) { s += v * p[i][j]; }); }); return s; };

  // ch 17: tokens per target pass, and speed-up when each drafted token costs c target passes
  Q.spec = function (a, k, c) { var E = a >= 1 ? k + 1 : (1 - Math.pow(a, k + 1)) / (1 - a); return { tok: E, up: E / (1 + c * k) }; };

  // ch 18: the buffers of the chapter: name, KB, first and last step
  Q.BUF = [['in', 150, 0, 1], ['a', 400, 1, 2], ['b', 400, 2, 4], ['c', 200, 3, 4], ['d', 200, 4, 7], ['e', 600, 5, 6], ['f', 600, 6, 7], ['g', 100, 7, 9], ['h', 300, 8, 9], ['out', 50, 9, 10]];
  Q.arena = function (ts, how) {
    var pl = []; if (how === 'own') { var o = 0; ts.forEach(function (t) { pl.push([t[0], t[1], t[2], t[3], o]); o += t[1]; }); }
    else (how === 'size' ? ts.slice().sort(function (a, b) { return b[1] - a[1]; }) : ts).forEach(function (t) {
      var off = 0; pl.filter(function (p) { return !(p[3] < t[2] || t[3] < p[2]); }).map(function (p) { return [p[4], p[4] + p[1]]; }).sort(function (a, b) { return a[0] - b[0]; }).some(function (c) { if (off + t[1] <= c[0]) return true; off = Math.max(off, c[1]); return false; });
      pl.push([t[0], t[1], t[2], t[3], off]); });
    var low = 0; for (var s = 0; s <= 10; s++) low = Math.max(low, ts.reduce(function (x, t) { return x + (t[2] <= s && s <= t[3] ? t[1] : 0); }, 0));
    return { pl: pl, size: Math.max.apply(null, pl.map(function (p) { return p[4] + p[1]; })), low: low };
  };

  // ch 20: 70 B weights read at 8 TB/s
  Q.stack = function (keep, bits, tok, eff) { var f = function (k, b, t) { var gb = 70 * k * b / 8; return { gb: gb, tps: t * 8000 * eff / gb }; }; return [f(1, 16, 1), f(keep, 16, 1), f(keep, bits, 1), f(keep, bits, tok)]; };

  // ch 21: what each toolkit writes and what each target reads (tables of the chapter)
  Q.KITS = { modelopt: ['ModelOpt', ['ModelOpt HF checkpoint', 'ONNX QDQ']], llmc: ['llm-compressor', ['compressed-tensors']], gptqm: ['GPTQModel', ['GPTQ safetensors', 'GGUF']], ort: ['ONNX Runtime quantization', ['ONNX QDQ']], nncf: ['NNCF', ['OpenVINO IR']], aimet: ['AIMET', ['QNN encodings', 'ONNX QDQ']], coreml: ['coremltools', ['Core ML package']], litert: ['LiteRT', ['.tflite']], gguf: ['llama.cpp', ['GGUF']], brev: ['Brevitas', ['QONNX']] };
  Q.TARG = { trtllm: ['NVIDIA server, TensorRT-LLM', ['ModelOpt HF checkpoint'], 'modelopt'], vllm: ['Server with vLLM', ['compressed-tensors', 'ModelOpt HF checkpoint', 'GPTQ safetensors'], 'llmc'], trt: ['Jetson or RTX, TensorRT', ['ONNX QDQ'], 'modelopt'], intel: ['Intel processor, OpenVINO', ['OpenVINO IR', 'ONNX QDQ'], 'nncf'], snap: ['Snapdragon NPU', ['QNN encodings', 'ONNX QDQ'], 'aimet'], apple: ['iPhone or Mac, Core ML', ['Core ML package'], 'coreml'], droid: ['Android app, LiteRT', ['.tflite'], 'litert'], lap: ['Laptop, llama.cpp', ['GGUF'], 'gguf'], fpga: ['FPGA, FINN', ['QONNX'], 'brev'] };
  Q.plug = function (kit, target) { var o = Q.KITS[kit][1], t = Q.TARG[target][1]; return o.filter(function (f) { return t.indexOf(f) >= 0; }); };

  // ch 22: difference between two models on the same n questions, from the answers that changed
  Q.paired = function (n, flips, good) { var b = flips * good, c = flips * (1 - good), d = b - c; return { d: d, half: 1.96 * Math.sqrt(Math.max(0, flips - d * d) / n) }; };
  Q.need = function (flips, d) { return Math.ceil(1.96 * 1.96 * (flips - d * d) / (d * d)); };

  // ch 23: a convolution as a matrix product on patches
  Q.IMG = [[0, 0, 3, 3, 0, 0], [0, 3, 0, 0, 3, 0], [0, 0, 0, 0, 3, 0], [0, 0, 0, 3, 0, 0], [0, 0, 3, 0, 0, 0], [0, 3, 3, 3, 3, 0]];
  Q.unfold = function (img, stride, pad) { var n = img.length, out = [], at = []; for (var i = -pad; i + 3 <= n + pad; i += stride) for (var j = -pad; j + 3 <= n + pad; j += stride) { var r = []; for (var u = 0; u < 3; u++) for (var v = 0; v < 3; v++) r.push((img[i + u] || [])[j + v] || 0); out.push(r); at.push([i, j]); } return { rows: out, at: at }; };

  // ch 24: MobileNetV2 with a width multiplier and an input size
  Q.mbv2 = function (al, res) {
    function dv(v) { var n = Math.max(8, Math.floor(v + 4) - Math.floor(v + 4) % 8); return n < 0.9 * v ? n + 8 : n; }
    var H = Math.ceil(res / 2), C = dv(32 * al), g = { first: [9 * 3 * C, 9 * 3 * C * H * H], pw: [0, 0], dw: [0, 0], fc: [0, 0] };
    function add(k, w, o) { g[k][0] += w; g[k][1] += o; }
    [[1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2], [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1]].forEach(function (b) { var c = dv(b[1] * al); for (var i = 0; i < b[2]; i++) { var st = i ? 1 : b[3], E = C * b[0], Ho = Math.ceil(H / st); if (b[0] > 1) add('pw', C * E, C * E * H * H); add('dw', 9 * E, 9 * E * Ho * Ho); add('pw', E * c, E * c * Ho * Ho); H = Ho; C = c; } });
    var L = dv(1280 * Math.max(1, al)); add('pw', C * L, C * L * H * H); add('fc', L * 1000, L * 1000);
    var W = 0, M = 0; for (var k in g) { W += g[k][0]; M += g[k][1]; } return { g: g, W: W, M: M };
  };
  Q.mbSize = function (m, bits) { var s = 0; for (var k in m.g) s += m.g[k][0] * bits[k]; return s / 8 / 1e6; };

  if (typeof module !== 'undefined' && module.exports) { module.exports = Q; return; }
  root.MOPure2 = Q;

  // ================================================================ renderers
  var A = 'var(--acc)', I3 = 'var(--ink-3)', RU = 'var(--rule-2)', S = 'var(--sunk)', C1 = 'var(--c1)', C2 = 'var(--c2)', LABS = root.MOLabsExtra = {};
  // def: title, kind, wide, ctl: [[type, key, label, options…]], outs, size: [w, h], draw(st, K, ro) → [svg, note]
  function lab(name, def) {
    LABS[name] = function (host) {
      var K = root.MOKit, ui = K.shell(host, def.title, def.kind, def.wide), st = {}, W = {};
      def.ctl.forEach(function (c) { var o = c[3] || {}; st[c[1]] = c[2].v; var opt = { label: o.label || c[2].l, value: c[2].v, min: c[2].min, max: c[2].max, step: c[2].step, fmt: c[2].f, options: c[2].o }; W[c[1]] = K[c[0]](ui.ctl, opt, function (v) { st[c[1]] = v; draw(); }); });
      var ro = K.readouts(ui.view, def.outs), box = K.svgBox(ui.view, def.size[0], def.size[1]), nt = K.note(ui.view, '');
      function draw() { var r = def.draw(st, K, ro); box.draw(r[0]); nt.innerHTML = r[1]; }
      ui.reset.addEventListener('click', function () { def.ctl.forEach(function (c) { st[c[1]] = c[2].v; W[c[1]].set(c[2].v); }); draw(); }); draw();
    };
  }
  function pc(x, d) { return (100 * x).toFixed(d == null ? 0 : d) + ' %'; }

  lab('cle', { title: 'Turn one channel down, the next layer up', kind: 'PTQ', size: [560, 230],
    ctl: [['slider', 's', { l: 'how uneven the channels are', min: 1, max: 200, v: 100, f: function (v) { return v + '×'; } }], ['slider', 'a', { l: 'how much of the difference to move', min: 0, max: 100, step: 5, v: 0, f: function (v) { return v + ' %'; } }]],
    outs: [['w', 'steps left for the weakest channel, layer 1'], ['w2', 'the same, layer 2'], ['f', 'what the two layers compute']],
    draw: function (st, K, ro) {
      var c = Q.cle(st.s, st.a / 100), m1 = Math.min.apply(null, c.l1), m2 = Math.min.apply(null, c.l2), o = '';
      ro('w', K.fmt(m1, m1 < 10 ? 1 : 0) + ' of 127', m1 < 16 ? 'bad' : 'good'); ro('w2', K.fmt(m2, m2 < 10 ? 1 : 0) + ' of 127', m2 < 16 ? 'bad' : 'good'); ro('f', 'unchanged', 'good');
      [[c.l1, 'layer 1: INT8 steps used by each output channel', 0], [c.l2, 'layer 2: the same for its inputs', 285]].forEach(function (g) { o += K.T(g[2], 12, g[1].split(':')[0]) + K.T(g[2], 26, g[1].split(': ')[1], { size: 9 }); o += K.L(g[2], 200, g[2] + 265, 200, RU); g[0].forEach(function (v, i) { var h = 150 * v / 127, x = g[2] + 6 + i * 33; o += K.R(x, 200 - h, 24, h, v < 16 ? 'var(--c5)' : A, { op: .85 }) + K.T(x + 12, 195 - h, K.fmt(v, v < 10 ? 1 : 0), { anchor: 'middle' }) + K.T(x + 12, 214, 'c' + (i + 1), { anchor: 'middle' }); }); });
      return [o, 'All channels share one scale, so a quiet channel gets only a few of the 127 steps. Dividing a channel by s and multiplying the matching input of the next layer by s changes nothing in the result, because ReLU passes a positive factor through. At 100 % both layers have the range √(r₁·r₂) in every channel. The ranges here are made up.']; } });

  lab('mix', { title: 'Hand out the bits yourself', kind: 'Bit-width', size: [560, 215],
    ctl: [0, 1, 2, 3].map(function (i) { return ['select', 'b' + i, { l: 'layer ' + i + ', ' + Q.MIX.n[i].toLocaleString('en-US') + ' weights', v: '4', o: [['2', '2 bits'], ['3', '3 bits'], ['4', '4 bits'], ['8', '8 bits']] }]; }),
    outs: [['a', 'bits per weight on average'], ['l', 'loss added, yours'], ['m', 'lowest loss at this size']],
    draw: function (st, K, ro) {
      var b = [0, 1, 2, 3].map(function (i) { return +st['b' + i]; }), a = Q.mixAvg(b), l = Q.mixLoss(b), m = Q.mixBest(a), win = l <= m.l + 1e-12, o = '', mx = 0.02;
      ro('a', a.toFixed(2)); ro('l', '+' + l.toFixed(5), win ? 'good' : ''); ro('m', '+' + m.l.toFixed(5));
      o += K.T(70, 12, 'size of the layer at your bits') + K.T(330, 12, 'loss that comes from it (√ scale)');
      b.forEach(function (x, i) { var y = 26 + i * 44, w = 230 * Q.MIX.n[i] * x / (65536 * 8), d = Q.MIX.d3[i] * Math.pow(4, 3 - x), dw = 200 * Math.sqrt(Math.min(1, d / mx)); o += K.T(0, y + 18, 'layer ' + i) + K.R(70, y, Math.max(2, w), 28, C1, { op: .8 }) + K.R(330, y, Math.max(1, dw), 28, A, { op: .85 }) + K.T(336 + dw, y + 18, d.toFixed(5)); });
      return [o, (win ? '<b>Nothing beats your choice at this size.</b> ' : 'At ' + a.toFixed(2) + ' bits per weight or less, the best choice is <b>' + m.b.join(', ') + '</b>. ') + 'The four layers are the network trained in this chapter. The loss at 3 bits was measured there; the lab assumes that each bit more divides it by four and that the layers add up. The two small layers cause almost all of the harm.']; } });

  lab('ste', { title: 'One weight that cannot make up its mind', kind: 'QAT', size: [560, 230],
    ctl: [['slider', 't', { l: 'value the network wants', min: 0, max: 1, step: .01, v: .3, f: function (v) { return v.toFixed(2); } }], ['slider', 'n', { l: 'distance between grid points', min: .1, max: .5, step: .05, v: .25, f: function (v) { return v.toFixed(2); } }], ['slider', 'lr', { l: 'learning rate', min: .02, max: .5, step: .02, v: .1, f: function (v) { return v.toFixed(2); } }], ['slider', 'd', { l: 'pull towards the grid point', min: 0, max: 1, step: .1, v: 0, f: function (v) { return v ? v.toFixed(1) : 'off'; } }]],
    outs: [['f', 'flips in the second half'], ['q', 'value it ends on'], ['e', 'distance from the wish']],
    draw: function (st, K, ro) {
      var N = 200, r = Q.ste(st.t, st.n, st.lr, st.d, N), o = '', X = function (i) { return 34 + 516 * i / (N - 1); }, Y = function (v) { return 205 - 180 * v / 1.1; };
      ro('f', r.flips + ' of ' + r.late, r.flips ? 'bad' : 'good'); ro('q', r.last.toFixed(2)); ro('e', Math.abs(r.last - st.t).toFixed(3));
      for (var g = 0; g <= 1.1; g += st.n) o += K.L(34, Y(g), 550, Y(g), 'var(--rule)') + K.T(28, Y(g) + 3, g.toFixed(2), { anchor: 'end' });
      o += K.L(34, Y(st.t), 550, Y(st.t), C2, { dash: '5 4', w: 1.5 });
      o += K.P(r.w.map(function (v, i) { return (i ? 'L' : 'M') + X(i).toFixed(1) + ',' + Y(v).toFixed(1); }).join(''), I3, { w: 1.4 });
      var d = 'M' + X(0) + ',' + Y(r.q[0]); for (var i = 1; i < N; i++) { d += 'H' + X(i).toFixed(1); if (r.q[i] !== r.q[i - 1]) d += 'V' + Y(r.q[i]).toFixed(1); } o += K.P(d, A, { w: 2 }) + K.T(550, 226, 'training steps →', { anchor: 'end' });
      return [o, 'Grey: the hidden weight. Red: its rounded value. Dashed: the value the network wants. The gradient pretends that rounding is not there. If the wish lies between two grid points, the hidden weight is pushed over the border and back again for ever. A small learning rate makes this slower but does not end it. A pull towards the nearest point (dampening) lets it settle, if it is strong enough. One weight with a squared loss; a real network has millions of them.']; } });

  lab('ftmem', { title: 'What has to fit while you fine-tune', kind: 'LoRA', size: [560, 190],
    ctl: [['slider', 'p', { l: 'parameters', min: 1, max: 120, v: 70, f: function (v) { return v + ' B'; } }], ['slider', 'r', { l: 'rank of the adapters', min: 4, max: 128, step: 4, v: 16 }], ['select', 'g', { l: 'memory you have', v: '48', o: [['16', '16 GB'], ['24', '24 GB'], ['48', '48 GB'], ['80', '80 GB'], ['192', '192 GB']] }]],
    outs: [['f', 'train everything'], ['l', 'LoRA on BF16'], ['q', 'QLoRA on NF4']],
    draw: function (st, K, ro) {
      var g = +st.g, R = ['full', 'lora', 'qlora'].map(function (m) { return Q.ftMem(st.p, m, st.r); }), mx = Math.max(g * 1.25, R[1].base + R[1].opt, 20), o = '';
      ['f', 'l', 'q'].forEach(function (k, i) { var s = R[i].base + R[i].opt; ro(k, K.fmt(s, s < 1000 ? 1 : 0) + ' GB', s <= g ? 'good' : 'bad'); });
      R.forEach(function (x, i) { var y = 22 + i * 48, w = function (v) { return 450 * v / mx; }, a = Math.min(450, w(x.base)), b = Math.min(450 - a, w(x.opt)); o += K.T(0, y + 20, ['everything', 'LoRA', 'QLoRA'][i]) + K.R(80, y, a, 30, C1, { op: .8 }) + K.R(80 + a, y, Math.max(1.5, b), 30, A, { op: .85 }) + (w(x.base + x.opt) > 450 ? K.T(536, y + 20, '→') : ''); });
      o += K.L(80 + 450 * g / mx, 8, 80 + 450 * g / mx, 168, 'var(--ink)', { w: 2, dash: '5 4' }) + K.T(80 + 450 * g / mx, 182, 'your ' + g + ' GB', { anchor: 'middle' });
      return [o, 'Blue: the weights, and their gradients when they are trained. Red: what training adds. The sum of the chapter: 16 bytes per number that is trained, 2 bytes per frozen BF16 number, 4.127 bits per frozen NF4 number. At rank 16 about 0.4 % of the parameters are trained, and the share grows with the rank. Activations and the memory of the framework come on top.']; } });

  lab('crit', { title: 'Which weights can go?', kind: 'Pruning', size: [560, 235],
    ctl: [['select', 'c', { l: 'score', v: 'mag', o: [['mag', 'magnitude: |w|'], ['wanda', 'Wanda: |w| × size of its input']] }], ['slider', 'k', { l: 'weights to remove', min: 0, max: 11, v: 6 }]],
    outs: [['e', 'part of the output lost (energy)'], ['m', 'with magnitude'], ['w', 'with Wanda']],
    draw: function (st, K, ro) {
      var r = Q.prune(st.c, st.k), m = Q.prune('mag', st.k), w = Q.prune('wanda', st.k), o = '';
      ro('e', pc(r.err, 1), r.err > .1 ? 'bad' : 'good'); ro('m', pc(m.err, 1)); ro('w', pc(w.err, 1));
      o += K.T(0, 12, 'size of the weight') + K.T(0, 142, 'typical size of its input');
      Q.CR.w.forEach(function (v, i) { var x = 8 + i * 46, cut = r.cut.indexOf(i) >= 0, h = 96 * Math.abs(v), g = 62 * Q.CR.a[i] / 6; o += K.R(x, 118 - h, 34, h, cut ? 'none' : A, { op: cut ? 1 : .85, stroke: cut ? I3 : null }) + (cut ? K.L(x, 118, x + 34, 118 - h, I3) : '') + K.T(x + 17, 130, v.toFixed(2), { anchor: 'middle', size: 9 }); o += K.R(x, 212 - g, 34, g, C1, { op: cut ? .3 : .8 }) + K.T(x + 17, 226, Q.CR.a[i].toFixed(2), { anchor: 'middle', size: 9 }); });
      return [o, 'A small weight on a loud input can matter more than a large weight on a quiet one. The weight −0.08 has the loudest input, and magnitude is quick to throw it out. Twelve made-up weights with independent inputs, where |w| × input is the best possible score. When inputs move together, you also need the correction that SparseGPT makes.']; } });

  var cache = {};
  lab('svd', { title: 'How much of a table is really there?', kind: 'Low rank', size: [560, 235],
    ctl: [['select', 'm', { l: 'table, 24 × 24', v: 'face', o: [['face', 'a face'], ['plaid', 'a tablecloth'], ['noise', 'pure noise']] }], ['slider', 'k', { l: 'rank kept', min: 1, max: 24, v: 3 }]],
    outs: [['e', 'relative error'], ['n', 'numbers stored'], ['s', 'compared with the whole table']],
    draw: function (st, K, ro) {
      var c = cache[st.m] || (cache[st.m] = (function () { var M = Q.pic(st.m, 24); return { M: M, d: Q.svd(M) }; })()), B = Q.lowrank(c.M, c.d, st.k), e = Q.lrErr(c.d, st.k), n = 48 * st.k, o = '';
      ro('e', pc(e, 1), e < .1 ? 'good' : ''); ro('n', n + ' of 576'); ro('s', n < 576 ? K.fmt(576 / n, 1) + '× smaller' : 'no saving', n < 576 ? 'good' : 'bad');
      [[c.M, 0, 'the table'], [B, 190, 'rebuilt from rank ' + st.k]].forEach(function (g) { o += K.T(g[1], 12, g[2]); g[0].forEach(function (r, i) { r.forEach(function (v, j) { o += K.R(g[1] + j * 7, 20 + i * 7, 7.1, 7.1, 'var(--ink)', { op: Math.max(0, Math.min(1, 1 - v)).toFixed(2) }); }); }); o += '<rect x="' + g[1] + '" y="20" width="168" height="168" style="fill:none;stroke:var(--rule-2)"/>'; });
      o += K.T(385, 12, 'singular values'); c.d.s.forEach(function (v, i) { var h = 150 * Math.sqrt(v / c.d.s[0]); o += K.R(385 + i * 7, 188 - h, 5.5, h, i < st.k ? A : RU); }); o += K.T(385, 204, 'root scale, colour: kept');
      return [o, 'Each rank costs one column and one row: 48 numbers. The tablecloth has only stripes and needs rank 2. Noise has no pattern to use, so nothing is saved. Trained weights lie in between. From rank 12 on, the factors take as much room as the table.']; } });

  lab('rep', { title: 'Fold three roads into one', kind: 'Architecture', size: [560, 220],
    ctl: [['select', 'k', { l: '3 × 3 branch', v: 'edge', o: [['edge', 'edge finder'], ['blur', 'blur'], ['sharp', 'sharpen']] }], ['slider', 'o', { l: '1 × 1 branch, its weight', min: -4, max: 4, v: 2 }], ['check', 'i', { l: 'identity branch (the skip)', v: true }], ['slider', 'p', { l: 'middle pixel of the input', min: 0, max: 9, v: 5 }]],
    outs: [['t', 'three branches, added'], ['f', 'one fused kernel'], ['n', 'numbers per channel pair']],
    draw: function (st, K, ro) {
      var P = [[1, 2, 0], [3, st.p, 4], [2, 1, 6]], f = Q.fuse(st.k, st.o, st.i), a = Q.conv1(P, Q.K3[st.k]), t = a + st.o * st.p + (st.i ? st.p : 0), z = Q.conv1(P, f), o = '';
      ro('t', a + (st.o < 0 ? ' − ' : ' + ') + Math.abs(st.o * st.p) + (st.i ? ' + ' + st.p : '') + ' = ' + t); ro('f', String(z), z === t ? 'good' : 'bad'); ro('n', 9 + 1 + (st.i ? ' + skip' : '') + ' → 9');
      function grid(x, y, M, name, col) { o += K.T(x, y - 7, name); M.forEach(function (r, i) { r.forEach(function (v, j) { o += K.R(x + j * 27, y + i * 27, 26, 26, col, { op: v ? .2 : .06 }) + K.T(x + j * 27 + 13, y + i * 27 + 17, v, { anchor: 'middle', fill: 'var(--ink)', size: 11 }); }); }); }
      var e = function (v) { return [[0, 0, 0], [0, v, 0], [0, 0, 0]]; };
      grid(0, 72, P, 'input', C1); grid(135, 20, Q.K3[st.k], '3 × 3', A); grid(255, 20, e(st.o), '1 × 1, padded', A); grid(375, 20, e(st.i ? 1 : 0), 'identity', A); grid(255, 132, f, 'added up: one kernel', A); o += K.T(100, 116, '×', { size: 16 }) + K.T(236, 64, '+', { size: 16 }) + K.T(356, 64, '+', { size: 16 }) + K.T(294, 116, '↓', { size: 15, anchor: 'middle' });
      return [o, 'Convolution is linear: running three kernels and adding the results equals adding the kernels and running once. The 1 × 1 kernel and the identity are 3 × 3 kernels with zeros around them. Each branch must have its BatchNorm folded in first, and the activation has to come after the sum. One channel here; with many, the identity is a 1 only from a channel to itself.']; } });

  lab('spec', { title: 'How many words should the small model guess?', kind: 'Decoding', size: [560, 235],
    ctl: [['slider', 'a', { l: 'chance that a guess is accepted', min: .1, max: .98, step: .01, v: .75, f: function (v) { return v.toFixed(2); } }], ['slider', 'k', { l: 'guesses per round', min: 1, max: 16, v: 4 }], ['slider', 'c', { l: 'cost of one guess, in passes of the large model', min: .01, max: .4, step: .01, v: .05, f: function (v) { return v.toFixed(2); } }]],
    outs: [['t', 'words per round'], ['s', 'speed-up'], ['b', 'best number of guesses']],
    draw: function (st, K, ro) {
      var r = Q.spec(st.a, st.k, st.c), v = [], b = 1, k; for (k = 1; k <= 16; k++) { v[k] = Q.spec(st.a, k, st.c).up; if (v[k] > v[b]) b = k; }
      ro('t', K.fmt(r.tok, 2)); ro('s', K.fmt(r.up, 2) + '×', r.up > 1 ? 'good' : 'bad'); ro('b', b + ' (' + K.fmt(v[b], 2) + '×)');
      var mx = Math.max(2, v[b] * 1.12), Y = function (x) { return 200 - 175 * x / mx; }, o = '';
      for (k = 1; k <= 16; k++) { var x = 36 + (k - 1) * 32.5; o += K.R(x, Y(v[k]), 25, 200 - Y(v[k]), k === st.k ? A : k === b ? C2 : RU, { op: k === st.k || k === b ? .9 : .8 }) + K.T(x + 12, 214, k, { anchor: 'middle' }) + (k === st.k || k === b ? K.T(x + 12, Y(v[k]) - 5, K.fmt(v[k], 2), { anchor: 'middle' }) : ''); }
      o += K.L(30, Y(1), 556, Y(1), 'var(--ink)', { dash: '5 4' }) + K.T(26, Y(1) + 3, '1×', { anchor: 'end' }) + K.T(556, 230, 'guesses per round →', { anchor: 'end' });
      return [o, 'All guesses after the first wrong one are thrown away, so long rounds pay only when guesses are often right. The text stays exactly what the large model would have written. The formula is the one in this chapter: (1 − aᵏ⁺¹) / (1 − a) words, for 1 + c·k passes. It treats every guess as equally likely to be accepted, which real text is not.']; } });

  lab('arena', { title: 'Pack the buffers into one room', kind: 'Compiler', size: [560, 260],
    ctl: [['select', 'h', { l: 'how to place them', v: 'own', o: [['own', 'a place of its own for each'], ['time', 'in the order they appear'], ['size', 'the largest first']] }], ['slider', 'e', { l: 'size of buffer e', min: 100, max: 900, step: 50, v: 600, f: function (v) { return v + ' KB'; } }]],
    outs: [['s', 'memory needed'], ['l', 'cannot go below'], ['w', 'wasted']],
    draw: function (st, K, ro) {
      var B = Q.BUF.map(function (b) { return b[0] === 'e' ? ['e', st.e, 5, 6] : b; }), r = Q.arena(B, st.h), mx = Math.max(r.size, 1600), o = '', cs = [A, C1, C2, 'var(--c3)', 'var(--c4)', 'var(--c6)'];
      ro('s', r.size + ' KB', r.size === r.low ? 'good' : ''); ro('l', r.low + ' KB'); ro('w', pc(1 - r.low / r.size), r.size === r.low ? 'good' : 'bad');
      var X = function (t) { return 40 + t * 47; }, Y = function (k) { return 232 - 220 * k / mx; };
      for (var t = 0; t <= 11; t++) o += K.L(X(t), 12, X(t), 232, 'var(--rule)') + (t < 11 ? K.T(X(t) + 23, 246, t, { anchor: 'middle' }) : '');
      r.pl.forEach(function (p) { var i = B.findIndex(function (b) { return b[0] === p[0]; }), h = Y(p[4]) - Y(p[4] + p[1]); o += K.R(X(p[2]) + 1, Y(p[4] + p[1]) + .5, X(p[3] + 1) - X(p[2]) - 2, h - 1, cs[i % 6], { op: .75, rx: 2 }) + (h > 8 ? K.T((X(p[2]) + X(p[3] + 1)) / 2, Y(p[4] + p[1] / 2) + 3, p[0], { anchor: 'middle', fill: 'var(--ink)' }) : ''); });
      o += K.L(36, Y(r.low), 560, Y(r.low), 'var(--ink)', { dash: '5 4' }) + K.T(34, Y(r.low) + 3, r.low, { anchor: 'end' }) + K.T(558, 258, 'step of the network →', { anchor: 'end' });
      return [o, 'Each block is a buffer: as wide as the time it is needed, as high as its size. Two blocks may stand on the same place if they are not needed at the same time. The dashed line is the most that is alive in any one step. The ten buffers are those of the example in this chapter; the drawing is the memory from address 0 upwards.']; } });

  lab('gain', { title: 'Three savings that multiply', kind: 'Stacking', size: [560, 200],
    ctl: [['slider', 'k', { l: 'parameters kept by pruning', min: 40, max: 100, step: 5, v: 70, f: function (v) { return v + ' %'; } }], ['slider', 'b', { l: 'bits per weight', min: 2, max: 16, step: .5, v: 4.5 }], ['slider', 't', { l: 'words per pass with a drafter', min: 1, max: 5, step: .1, v: 3, f: function (v) { return v.toFixed(1); } }], ['slider', 'e', { l: 'share of the bandwidth you really get', min: 40, max: 100, step: 5, v: 100, f: function (v) { return v + ' %'; } }]],
    outs: [['g', 'weights'], ['s', 'words per second, at most'], ['x', 'faster than at the start']],
    draw: function (st, K, ro) {
      var r = Q.stack(st.k / 100, st.b, st.t, st.e / 100), o = '', mx = Math.max(r[3].tps, 100);
      ro('g', K.fmt(r[3].gb, 1) + ' GB'); ro('s', K.fmt(r[3].tps, 0)); ro('x', K.fmt(r[3].tps / r[0].tps, 1) + '×', 'good');
      ['BF16, 70 B', 'pruned', '+ fewer bits', '+ drafter'].forEach(function (n, i) { var y = 10 + i * 46, w = 390 * r[i].tps / mx; o += K.T(0, y + 20, n) + K.R(90, y, w, 30, i === 3 ? A : C1, { op: .85 }) + K.T(96 + w, y + 20, K.fmt(r[i].tps, 0) + (i ? '  (' + K.fmt(r[i].tps / r[i - 1].tps, 1) + '×)' : '')); });
      return [o, 'Each step works on a different cost: how many numbers there are, how large each is, and how many words one pass gives. That is why the factors multiply. A 70 B model on a memory of 8 TB/s, one reader, KV cache ignored: an upper limit, as in the chapter. The lab says nothing about accuracy, and each of the steps costs some.']; } });

  lab('plug', { title: 'Does the plug fit the socket?', kind: 'Toolkits', size: [560, 150],
    ctl: [['select', 't', { l: 'where the model will run', v: 'snap', o: Object.keys(Q.TARG).map(function (k) { return [k, Q.TARG[k][0]]; }) }], ['select', 'k', { l: 'toolkit you want to use', v: 'llmc', o: Object.keys(Q.KITS).map(function (k) { return [k, Q.KITS[k][0]]; }) }]],
    outs: [['f', 'does it fit?'], ['n', 'toolkits here that fit'], ['b', 'start with']],
    draw: function (st, K, ro) {
      var m = Q.plug(st.k, st.t), T = Q.TARG[st.t], D = Q.KITS[st.k], fit = Object.keys(Q.KITS).filter(function (k) { return Q.plug(k, st.t).length; }), o = '';
      ro('f', m.length ? 'yes' : 'no', m.length ? 'good' : 'bad'); ro('n', fit.length + ' of ' + Object.keys(Q.KITS).length); ro('b', Q.KITS[T[2]][0]);
      function col(x, list, t, w) { o += K.T(x, 14, t); list.forEach(function (f, i) { var h = m.indexOf(f) >= 0; o += K.R(x, 26 + i * 34, w, 27, h ? A : S, { op: h ? .22 : 1, stroke: h ? A : RU, rx: 4 }) + K.T(x + 9, 43 + i * 34, f, { fill: 'var(--ink)' }); }); }
      col(0, D[1], D[0] + ' writes', 200); col(350, T[1], T[0] + ' reads', 205);
      m.forEach(function (f) { o += K.P('M201 ' + (39 + D[1].indexOf(f) * 34) + 'C275 ' + (39 + D[1].indexOf(f) * 34) + ' 275 ' + (39 + T[1].indexOf(f) * 34) + ' 349 ' + (39 + T[1].indexOf(f) * 34), A, { w: 2.5 }); });
      if (!m.length) o += K.T(275, 60, 'no format in common', { anchor: 'middle', fill: 'var(--c5)' });
      return [o, (m.length ? 'They meet in <b>' + m.join('</b> and <b>') + '</b>. ' : 'You would have to convert, and that usually rounds a second time. Start again from BF16 with one of: <b>' + fit.map(function (k) { return Q.KITS[k][0]; }).join(', ') + '</b>. ') + 'From the two tables of this chapter, December 2026. A shared format is needed, but not enough: check that the operators and the kind of scales are supported too.']; } });

  lab('paired', { title: 'Is the difference real?', kind: 'Evaluation', size: [560, 150],
    ctl: [['slider', 'n', { l: 'questions in the test', min: 2, max: 4.3, step: .02, v: 3, f: function (v) { return Math.round(Math.pow(10, v)).toLocaleString('en-US'); } }], ['slider', 'f', { l: 'answers that changed', min: 1, max: 30, step: .5, v: 5, f: function (v) { return v + ' %'; } }], ['slider', 'g', { l: 'changes that were for the better', min: 0, max: 100, step: 2, v: 40, f: function (v) { return v + ' %'; } }]],
    outs: [['d', 'difference in accuracy'], ['i', '95 % interval'], ['q', 'questions needed to be sure']],
    draw: function (st, K, ro) {
      var n = Math.round(Math.pow(10, st.n)), r = Q.paired(n, st.f / 100, st.g / 100), lo = 100 * (r.d - r.half), hi = 100 * (r.d + r.half), sure = lo > 0 || hi < 0, o = '', mx = 12, X = function (v) { return 280 + 265 * Math.max(-mx, Math.min(mx, v)) / mx; }, sg = function (v) { return (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(1); };
      ro('d', sg(100 * r.d) + ' points'); ro('i', sg(lo) + ' to ' + sg(hi), sure ? 'good' : 'bad'); ro('q', r.d ? Q.need(st.f / 100, r.d).toLocaleString('en-US') : 'no difference');
      [-10, -5, 0, 5, 10].forEach(function (v) { o += K.L(X(v), 20, X(v), 110, v ? 'var(--rule)' : 'var(--ink)', { w: v ? 1 : 1.6 }) + K.T(X(v), 126, sg(v) || '0', { anchor: 'middle' }); });
      o += K.R(X(lo), 50, Math.max(2, X(hi) - X(lo)), 26, sure ? A : I3, { op: .35, rx: 4 }) + K.R(X(100 * r.d) - 2, 42, 4, 42, sure ? A : 'var(--ink-2)') + K.T(0, 14, 'worse than the original') + K.T(560, 14, 'better', { anchor: 'end' }) + K.T(560, 146, 'points of accuracy', { anchor: 'end' });
      return [o, (sure ? 'The interval does not touch zero: <b>the difference is real</b>, as far as this test can tell. ' : 'The interval contains zero: <b>this test cannot tell the two models apart</b>. ') + 'Both models answer the same questions, so only the answers that changed count. The usual normal formula for paired answers; for the chapter’s example (1,000 questions, 4.9 % changed) it gives the same interval as the bootstrap there, to 0.1 points.']; } });

  lab('unfold', { title: 'A convolution is a table times a list', kind: 'CNN and LLM', size: [560, 270], wide: false,
    ctl: [['slider', 'p', { l: 'patch', min: 1, max: 64, v: 9 }], ['select', 'k', { l: 'kernel', v: 'edge', o: [['edge', 'edge finder'], ['blur', 'blur'], ['sharp', 'sharpen']] }], ['select', 's', { l: 'stride', v: '1', o: [['1', '1'], ['2', '2']] }], ['check', 'z', { l: 'a border of zeros', v: false }]],
    outs: [['t', 'table of patches'], ['v', 'this row × kernel'], ['c', 'each input pixel is used']],
    draw: function (st, K, ro) {
      var u = Q.unfold(Q.IMG, +st.s, st.z ? 1 : 0), i = (st.p - 1) % u.rows.length, ker = Q.K3[st.k], kk = [].concat.apply([], ker), row = u.rows[i], y = row.reduce(function (s, v, j) { return s + v * kk[j]; }, 0), at = u.at[i], o = '', c = 24, ox = 24, oy = 44;
      ro('t', u.rows.length + ' rows × 9'); ro('v', String(y)); ro('c', K.fmt(u.rows.length * 9 / 36, 1) + ' times on average');
      o += K.T(ox, 12, 'image'); Q.IMG.forEach(function (r, a) { r.forEach(function (v, b) { o += K.R(ox + b * c, oy + a * c, c - 1, c - 1, 'var(--ink)', { op: v ? .55 : .06 }); }); });
      o += '<rect x="' + (ox + at[1] * c - 1) + '" y="' + (oy + at[0] * c - 1) + '" width="' + (3 * c + 1) + '" height="' + (3 * c + 1) + '" style="fill:none;stroke:var(--acc);stroke-width:2.5"/>';
      o += K.T(215, 12, 'its patches, one per row'); var rh = Math.min(12, 230 / u.rows.length); u.rows.forEach(function (r, a) { r.forEach(function (v, b) { o += K.R(215 + b * 15, 20 + a * rh, 14, rh - .8, a === i ? A : 'var(--ink)', { op: v ? (a === i ? .9 : .4) : (a === i ? .25 : .06) }); }); });
      o += K.T(368, 30 + i * 0, '×', { size: 15 }) + K.T(392, 12, 'kernel') + kk.map(function (v, b) { return K.R(392, 20 + b * 20, 34, 18, C1, { op: v ? .25 : .08 }) + K.T(409, 33 + b * 20, v, { anchor: 'middle', fill: 'var(--ink)' }); }).join('') + K.T(446, 30, '=', { size: 15 }) + K.T(472, 12, 'output');
      u.rows.forEach(function (r, a) { o += K.R(472, 20 + a * rh, 40, rh - .8, a === i ? A : I3, { op: a === i ? .9 : .25 }); }); o += K.T(520, 20 + i * rh + rh / 2 + 4, y, { fill: 'var(--ink)', size: 12 });
      return [o, 'Cut the image into patches, write each patch as a row, and the convolution is a plain matrix product: the same thing as a linear layer in a language model. That is why GPTQ, AWQ or SparseGPT need no change for a CNN, only this table as their input. The picture is a 2 on 6 × 6 pixels, one channel.']; } });

  lab('mbv2', { title: 'Where the weights are, and where the work is', kind: 'CNN', size: [560, 190],
    ctl: [['slider', 'a', { l: 'width of the network', min: .35, max: 1.4, step: .05, v: 1, f: function (v) { return v.toFixed(2) + '×'; } }], ['slider', 'r', { l: 'size of the image', min: 96, max: 320, step: 32, v: 224, f: function (v) { return v + ' px'; } }], ['select', 'p', { l: 'pointwise and classifier', v: '8', o: [['8', '8 bits'], ['4', '4 bits']] }], ['select', 'd', { l: 'depthwise and first layer', v: '8', o: [['8', '8 bits'], ['4', '4 bits']] }]],
    outs: [['w', 'size of the weights'], ['m', 'multiply-adds'], ['n', 'numbers']],
    draw: function (st, K, ro) {
      var m = Q.mbv2(st.a, st.r), b = { first: +st.d, dw: +st.d, pw: +st.p, fc: +st.p }, o = '', y = 0;
      ro('w', K.fmt(Q.mbSize(m, b), 2) + ' MB'); ro('m', K.fmt(m.M / 1e6, 0) + ' M'); ro('n', K.fmt(m.W / 1e6, 2) + ' M');
      o += K.T(96, 12, 'share of the weights') + K.T(336, 12, 'share of the work');
      [['first', 'first layer'], ['pw', 'pointwise'], ['dw', 'depthwise'], ['fc', 'classifier']].forEach(function (g, i) { y = 24 + i * 40; var a = m.g[g[0]][0] / m.W, c = m.g[g[0]][1] / m.M; o += K.T(0, y + 18, g[1]) + K.R(96, y, Math.max(1, 180 * a), 28, C1, { op: b[g[0]] === 4 ? .45 : .85 }) + K.T(102 + 180 * a, y + 18, pc(a, 1)) + K.R(336, y, Math.max(1, 170 * c), 28, A, { op: .85 }) + K.T(342 + 170 * c, y + 18, pc(c, 1)); });
      return [o, 'MobileNetV2, counted layer by layer. The classifier holds a third of the weights and does almost none of the work, so 4 bits there save memory but no time. The depthwise layers hold 2 % of the weights and are the most sensitive: keep them at 8 bits, it costs almost nothing. A smaller image reduces only the work, a thinner network reduces both.']; } });
})(typeof window !== 'undefined' ? window : this);
