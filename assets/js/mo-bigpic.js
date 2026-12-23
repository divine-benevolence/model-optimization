/* ==========================================================================
   Model Optimization — The Big Picture: the scenes.
   One scene = { id, act, title, scale, draw() }; draw() returns the inside of a
   640 × 420 SVG and is called by mo-scrolly.js when its card is read.
   Numbers are computed here from the same functions the labs use (MOPure) and
   collected in N, or measured by tools/crossover_bench.py (N.cx, which must
   equal _data/crossover.yml). tools/test_labs.js checks both.
   ========================================================================== */
(function (root) {
  'use strict';
  var P0 = root.MOPure || (typeof require === 'function' ? require('./mo-labs.js') : null);
  if (!P0) return;

  // ------------------------------------------------------------ helpers
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
  function r1(v) { return Math.round(v * 10) / 10; }
  function T(x, y, s, c) { return '<text x="' + r1(x) + '" y="' + r1(y) + '"' + (c ? ' class="' + c + '"' : '') + '>' + esc(s) + '</text>'; }
  function R(x, y, w, h, c, rx) { return '<rect x="' + r1(x) + '" y="' + r1(y) + '" width="' + r1(Math.max(0, w)) + '" height="' + r1(Math.max(0, h)) + '" rx="' + (rx == null ? 5 : rx) + '" class="' + (c || 'bx') + '"/>'; }
  function P(d, c) { return '<path d="' + d + '" class="' + (c || 'ln') + '"/>'; }
  function L(x1, y1, x2, y2, c) { return '<line x1="' + r1(x1) + '" y1="' + r1(y1) + '" x2="' + r1(x2) + '" y2="' + r1(y2) + '" class="' + (c || 'ln') + '"/>'; }
  function O(x, y, r, c) { return '<circle cx="' + r1(x) + '" cy="' + r1(y) + '" r="' + r + '" class="' + (c || 'bx') + '"/>'; }
  function G(inner, d) { return '<g class="in" style="--d:' + (d || 0) + 's">' + inner + '</g>'; }
  function A(x1, y1, x2, y2, c) {
    var a = Math.atan2(y2 - y1, x2 - x1), s = 7, cl = c || 'ln';
    return L(x1, y1, x2, y2, cl) + '<path d="M' + r1(x2) + ' ' + r1(y2) + ' L' + r1(x2 - s * Math.cos(a - .45)) + ' ' + r1(y2 - s * Math.sin(a - .45)) + ' L' + r1(x2 - s * Math.cos(a + .45)) + ' ' + r1(y2 - s * Math.sin(a + .45)) + 'Z" class="ah' + (cl.indexOf('ac') !== -1 ? ' ah-ac' : '') + '"/>';
  }
  function box(x, y, w, h, c, t, sub) { return R(x, y, w, h, c, 8) + T(x + w / 2, y + h / 2 + (sub ? -2 : 5), t, 'h mid') + (sub ? T(x + w / 2, y + h / 2 + 14, sub, 'mid') : ''); }
  function line(pts, c) { return P('M' + pts.map(function (p) { return r1(p[0]) + ' ' + r1(p[1]); }).join('L'), c); }
  function fx(v, d) { return v.toFixed(d == null ? 1 : d); }

  // ------------------------------------------------------------ numbers
  var N = {};
  N.gb = 70e9 * 16 / 8 / 1e9;                                   // 140 GB
  N.h100 = { bw: 3.35e12, bf16: 989e12, mem: 80 };              // Chapter 1
  N.ridge = N.h100.bf16 / N.h100.bw;                            // 295 op/byte
  N.ai = function (m) { return 2 * m * 8192 * 8192 / ((m * 8192 + 8192 * 8192 + m * 8192) * 2); };
  N.conv = { std: 9 * 256 * 256, dw: 9 * 256 + 256 * 256, lr: 9 * 256 * 64 + 64 * 256 };   // multiplications per pixel, 256 → 256 channels
  N.gauss = P0.sample('gauss', 8000, 3);
  N.uc = function (bits) { var o = []; for (var c = 1; c <= 6.01; c += .1) o.push([c, P0.mseSym(N.gauss, c, bits)]); return o; };
  N.umin = function (bits) { return N.uc(bits).reduce(function (a, b) { return b[1] < a[1] ? b : a; })[0]; };
  // Two weights in units of the grid step, inputs correlated at 0.9: nearest point against best point
  N.w2 = [1.42, .45]; N.rho = .9;
  N.q2 = function (p) { var a = p[0] - N.w2[0], b = p[1] - N.w2[1]; return a * a + b * b + 2 * N.rho * a * b; };
  N.near = [Math.round(N.w2[0]), Math.round(N.w2[1])];
  N.best = (function () { var b = null; for (var i = 0; i < 4; i++) for (var j = -1; j < 3; j++) if (!b || N.q2([i, j]) < N.q2(b)) b = [i, j]; return b; })();
  // Activations with one loud channel, and the same vector after an orthonormal Hadamard rotation
  N.act = [1.1, -.7, .4, 9, -.9, .6, -.3, .8, .5, -1, .7, -.4, .9, -.6, .3, -.8];
  N.rot = Array.prototype.slice.call(P0.fwht(Float64Array.from(N.act)));
  N.rotMax = Math.max.apply(null, N.rot.map(Math.abs));
  // Chapter 20: 70B on one B200 at batch 1, memory-bandwidth bound
  N.gain = [[1, 16, 1], [.7, 16, 1], [.7, 4.5, 1], [.7, 4.5, 3]].map(function (s) { return s[2] * 8e12 / (70e9 * s[0] * s[1] / 8); });
  // Measured by tools/crossover_bench.py: agreement with the FP32 network, W4, first and last layer 8-bit
  N.cx = /*CX*/{"resnet18": {"rtn": 11.1, "bc": 79.5, "gptq": 91.8, "gptqbc": 91.8}, "mobilenetv2": {"rtn": 14.0, "bc": 78.0, "gptq": 83.8, "gptqbc": 87.6}}/*CX*/;

  // ------------------------------------------------------------ scenes
  var ACTS = ['Find the bottleneck', 'Fewer bits', 'Less work', 'Two worlds, one toolbox', 'Put it together'], S = [];
  function add(id, act, title, scale, draw) { S.push({ id: id, act: act, title: title, scale: scale, draw: draw }); }

  // ================================================= I — find the bottleneck
  add('cost', 0, 'Three numbers decide the bill', '70 B weights', function () {
    var s = '', y = 70, W = 2.4;
    s += G(T(40, 40, 'Bytes: does it fit?', 'lg') + R(40, y - 14, 140 * W, 40, 'k1') + T(52, y + 11, 'weights in BF16: ' + N.gb + ' GB', 'h'), 0);
    s += G(R(40, y + 36, 80 * W, 26, 'none') + T(52, y + 54, 'one H100: 80 GB') + L(40 + 80 * W, y - 22, 40 + 80 * W, y + 66, 'ac dash'), .3);
    s += G(T(40, 190, 'Operations: how much math?', 'lg') + R(40, 204, 336, 40, 'k2') + T(52, 229, '140 billion multiply-adds for every word', 'h'), .6);
    s += G(T(40, 300, 'Fit: is the chip busy or waiting?', 'lg'), .9);
    for (var i = 0; i < 28; i++) s += G(R(40 + i * 20, 314, 17, 40, i % 7 === 0 ? 'k5' : 'none', 3), .95 + i * .015);
    s += G(T(40, 376, 'math units: 1 in 7 working, the rest waiting for data'), 1.4);
    return s;
  });

  add('roof', 0, 'The roofline: find your point', 'H100', function () {
    var x0 = 80, y0 = 340, w = 520, h = 270, lx = function (v) { return x0 + (Math.log10(v) + .4) / 4.2 * w; }, ly = function (g) { return y0 - (Math.log10(g) - 11.8) / 3.7 * h; };
    var perf = function (ai) { return Math.min(ai * N.h100.bw, N.h100.bf16); }, s = '';
    s += R(x0, y0 - h, lx(N.ridge) - x0, h, 'k1 soft', 0) + R(lx(N.ridge), y0 - h, x0 + w - lx(N.ridge), h, 'k4 soft', 0);
    s += L(x0, y0, x0 + w, y0) + L(x0, y0, x0, y0 - h);
    s += G(line([[lx(.45), ly(perf(.45))], [lx(N.ridge), ly(perf(N.ridge))], [x0 + w, ly(N.h100.bf16)]], 'ac bold'), .1);
    s += G(T(x0 + 14, y0 - h + 24, 'memory-bound', 'h') + T(x0 + 14, y0 - h + 42, 'shrink the weights'), .4) + G(T(x0 + w - 8, y0 - 34, 'compute-bound', 'h end') + T(x0 + w - 8, y0 - 16, 'faster math', 'end'), .6);
    [[1, 'one word at a time', 12, 18], [64, '64 users at once', -122, -8], [2048, 'reading a prompt', -4, 30]].forEach(function (p, i) { var ai = N.ai(p[0]); s += G(O(lx(ai), ly(perf(ai)), 7, 'tok') + T(lx(ai) + p[2], ly(perf(ai)) + p[3], p[1], (i === 2 ? 'h mid' : 'h') + ' halo'), .8 + i * .25); });
    s += G(L(lx(N.ridge), y0, lx(N.ridge), ly(N.h100.bf16), 'ac dash') + T(lx(N.ridge), y0 + 18, 'ridge: ' + Math.round(N.ridge), 'mid acc'), .5);
    s += T(x0 + w / 2 - 60, y0 + 44, 'operations per byte moved →', 'mid') + T(x0 - 6, y0 - h - 10, 'speed ↑');
    return s;
  });

  add('levers', 0, 'Five levers', 'every technique pulls one', function () {
    var L5 = [['Represent', 'fewer bits per number', 'k1', [1, 1, .6]], ['Skip', 'work that does not matter', 'k3', [.6, 1, .3]], ['Reshape', 'cheaper computation', 'k4', [.7, .9, .2]], ['Recover', 'accuracy, to go further', 'k2', [0, 0, 0]], ['Map', 'onto the hardware', 'k5', [.2, .1, 1]]], s = '';
    s += T(392, 36, 'bytes', 'mid') + T(472, 36, 'operations', 'mid') + T(556, 36, 'chip fit', 'mid');
    L5.forEach(function (l, i) {
      var y = 52 + i * 70;
      s += G(R(24, y, 300, 54, l[2], 9) + T(42, y + 24, l[0], 'lg') + T(42, y + 42, l[1]), i * .18);
      l[3].forEach(function (v, k) { var cx = 392 + k * 82; s += G(O(cx, y + 27, 20, 'none') + (v ? O(cx, y + 27, 6 + 13 * v, l[2]) : ''), .2 + i * .18 + k * .05); });
    });
    return s + G(T(24, 412, 'Bigger circle: the lever moves that cost more. Recover buys room for the others.'), 1.3);
  });

  add('fork', 0, 'The hardware picks the datatype', '120 → about 5', function () {
    var H = [['Blackwell GPU', 'NVFP4 W4A4', 'k1'], ['Hopper GPU', 'FP8 W8A8', 'k2'], ['One consumer GPU', 'W4A16', 'k4'], ['Laptop, CPU', 'W4A8 (GGUF)', 'k4'], ['Phone NPU', 'INT8 W8A8', 'k3'], ['FPGA', 'any: W2A2 to W8A8', 'k6']], s = '';
    s += G(box(20, 170, 130, 80, 'acb', 'Your model', 'and what hurts'), 0);
    H.forEach(function (h, i) { var y = 22 + i * 64; s += G(P('M150 210 C190 210 180 ' + (y + 24) + ' 214 ' + (y + 24), 'ln thin') + box(216, y, 170, 48, 'bx', h[0]) + A(386, y + 24, 424, y + 24, 'ac') + box(428, y, 190, 48, h[2], h[1]), .15 + i * .15); });
    return s;
  });

  // ======================================================= II — fewer bits
  add('grid', 1, 'Round to a grid', '4 bits = 16 marks', function () {
    var x0 = 70, w = 500, y = 150, st = w / 15, s = '', i, v = 9.37, X = x0 + v * st;
    s += L(x0, y, x0 + w, y); for (i = 0; i < 16; i++) s += G(L(x0 + i * st, y - 9, x0 + i * st, y + 9, i === 9 ? 'ac bold' : 'ln') + T(x0 + i * st, y + 28, i - 8, 'mid sm'), i * .03);
    s += G(O(X, y - 46, 7, 'tok') + T(X + 14, y - 42, 'a weight', 'h') + A(X, y - 36, x0 + 9 * st + 2, y - 12, 'ac'), .6);
    s += G(O(x0 + w + 40, y - 46, 7, 'bad') + A(x0 + w + 36, y - 38, x0 + w + 4, y - 12), .9) + G(T(x0 + w + 48, y - 64, 'too large: clipped', 'end h'), .9);
    s += G(T(x0, 226, 'store: 1', 'lg') + T(x0, 248, 'four switches: 0 0 0 1', 'code'), 1.1) + G(T(x0 + 230, 226, 'use: 1 × scale', 'lg') + T(x0 + 230, 248, 'close to the weight, not equal', ''), 1.3);
    var bx = x0; s += G(R(bx, 292, 240, 62, 'k1', 8) + T(bx + 16, 318, 'rounding error', 'h') + T(bx + 16, 338, 'at most half a step'), 1.5) + G(R(bx + 260, 292, 240, 62, 'bad', 8) + T(bx + 276, 318, 'clipping error', 'h') + T(bx + 276, 338, 'grows with the distance'), 1.7);
    return s;
  });

  add('wxay', 1, 'Reading W and A', 'weights · activations', function () {
    var D = [['BF16', 16, 16, 'where you start'], ['W8A8', 8, 8, 'SmoothQuant, CNN PTQ'], ['W4A16', 4, 16, 'GPTQ, AWQ'], ['W4A8', 4, 8, 'GGUF on CPU, AdaRound'], ['W4A4', 4, 4, 'QuaRot, NVFP4']], s = '';
    s += T(130, 38, 'weights: memory traffic', 'h') + T(372, 38, 'math: the wider of the two', 'h');
    D.forEach(function (d, i) { var y = 54 + i * 70, m = Math.max(d[1], d[2]); s += G(T(24, y + 32, d[0], 'lg') + R(130, y + 10, d[1] * 11, 32, 'k1') + T(130 + d[1] * 11 + 8, y + 32, d[1] + ' bit') + R(372, y + 10, m * 9.5, 32, 'k2') + T(372 + m * 9.5 + 8, y + 32, m + ' bit') + T(130, y + 57, d[3]), i * .2); });
    return s;
  });

  add('formats', 1, 'INT4 and FP4', '16 codes each', function () {
    var x0 = 320, s = '', i, fp = [0, .5, 1, 1.5, 2, 3, 4, 6];
    s += T(24, 40, 'INT4: even marks', 'lg'); s += L(60, 80, 580, 80); for (i = -8; i < 8; i++) s += G(L(x0 + i * 32, 68, x0 + i * 32, 92, 'lc1'), (i + 8) * .03);
    s += T(24, 150, 'FP4 (E2M1): dense near zero', 'lg'); s += L(60, 190, 580, 190); fp.forEach(function (v, k) { [1, -1].forEach(function (q) { if (v || q > 0) s += G(L(x0 + q * v * 40, 178, x0 + q * v * 40, 202, 'lc2') + (q > 0 ? T(x0 + v * 40, 220, v, 'mid sm') : ''), .5 + k * .05); }); });
    s += G(T(24, 270, 'Each block of 16 values has its own scale', 'lg'), 1);
    var H = [6, 9, 5, 8, 7, 4, 9, 6], big = [6, 9, 5, 60, 7, 4, 9, 6];
    [H, big, H, H].forEach(function (b, k) { var x = 40 + k * 145, sc = k === 1 ? .8 : 5; s += G(R(x, 286, 130, 74, k === 1 ? 'bad' : 'k2', 6) + b.map(function (v, j) { return R(x + 8 + j * 14.5, 352 - v * sc, 11, v * sc, k === 1 && j !== 3 ? 'hist' : 'stair', 2); }).join('') + T(x + 65, 380, k === 1 ? 'spoiled by one value' : 'fine', 'mid'), 1.1 + k * .15); });
    return s;
  });

  add('ucurve', 1, 'The U-curve', 'clip at ' + fx(N.umin(4)) + 'σ for 4 bits', function () {
    var x0 = 70, y0 = 340, w = 520, h = 280, X = function (c) { return x0 + (c - 1) / 5 * w; }, Y = function (e) { return y0 - (Math.log10(e) + 4.6) / 4 * h; }, s = '';
    s += L(x0, y0, x0 + w, y0) + L(x0, y0, x0, y0 - h);
    [[4, 'ac bold', '4-bit'], [8, 'lc2', '8-bit']].forEach(function (b, k) {
      var u = N.uc(b[0]), m = N.umin(b[0]), e = P0.mseSym(N.gauss, m, b[0]);
      s += G(line(u.map(function (p) { return [X(p[0]), Y(p[1])]; }), b[1]), k * .5) + G(O(X(m), Y(e), 6, 'tok') + L(X(m), Y(e) + 8, X(m), y0, 'ln thin dash') + T(X(m) + 6, Y(e) - 26, b[2] + ': best near ' + fx(m) + 'σ', 'h halo'), .4 + k * .5);
    });
    s += G(T(x0 + 10, y0 - h + 6, '← too tight: clipping', 'h') + T(x0 + w, y0 - h + 6, 'too wide: coarse steps →', 'h end'), 1.1);
    for (var c = 1; c <= 6; c++) s += T(X(c), y0 + 18, c + 'σ', 'mid sm');
    return s + T(x0 + w / 2, y0 + 42, 'where you clip', 'mid') + T(x0 - 6, y0 - h - 12, 'error ↑ (log scale)');
  });

  add('rounding', 1, 'Nearest is not best', 'two weights, correlated inputs', function () {
    var u = 128, x0 = 60, y0 = 330, X = function (a) { return x0 + (a + .35) * u; }, Y = function (b) { return y0 - (b + .35) * u; }, s = '', i, j;
    // ellipses of equal output error: axes along (1,1) and (1,−1), lengths 1/√(1±ρ)
    [N.q2(N.best), .3, N.q2(N.near), 1.3].forEach(function (q, k) { var ra = Math.sqrt(q / (1 - N.rho)) * u, rb = Math.sqrt(q / (1 + N.rho)) * u; s += G('<ellipse cx="' + r1(X(N.w2[0])) + '" cy="' + r1(Y(N.w2[1])) + '" rx="' + r1(ra) + '" ry="' + r1(rb) + '" transform="rotate(45 ' + r1(X(N.w2[0])) + ' ' + r1(Y(N.w2[1])) + ')" class="' + (k === 0 ? 'ac' : 'ln thin') + '"/>', k * .15); });
    s = '<clipPath id="bpr"><rect x="20" y="10" width="420" height="370" rx="8"/></clipPath><g clip-path="url(#bpr)">' + s;
    for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) s += O(X(i), Y(j), 5, 'pt');
    s += '</g>';
    s += G(O(X(N.w2[0]), Y(N.w2[1]), 7, 'tok') + T(X(N.w2[0]) + 12, Y(N.w2[1]) - 10, 'true weights', 'h halo'), .6);
    s += G(O(X(N.near[0]), Y(N.near[1]), 11, 'bad') + T(X(N.near[0]) - 12, Y(N.near[1]) + 28, 'nearest', 'h mid halo'), 1) + G(O(X(N.best[0]), Y(N.best[1]), 11, 'acb') + T(X(N.best[0]) + 4, Y(N.best[1]) + 28, 'best', 'h mid halo'), 1.4);
    s += G(R(462, 70, 162, 112, 'bad', 9) + T(478, 96, 'nearest point', 'h') + T(478, 126, fx(N.q2(N.near), 2), 'xl') + T(478, 160, 'output error'), 1.1) + G(R(462, 204, 162, 112, 'acb', 9) + T(478, 230, 'better point', 'h') + T(478, 260, fx(N.q2(N.best), 2), 'xl') + T(478, 294, Math.round(N.q2(N.near) / N.q2(N.best)) + ' times smaller'), 1.5);
    return s + T(20, 404, 'weight 1 →   (weight 2 upward; ellipses join equal output error)');
  });

  add('outliers', 1, 'Move it, spread it, contain it', 'one channel at 9.0', function () {
    var s = '', B = function (x, y, a, k, cls, hi) { var o = L(x, y, x + 264, y); a.forEach(function (v, i) { var hh = Math.abs(v) * k; o += R(x + i * 16.5, y - hh, 13, hh, i === hi ? 'bad' : cls, 2); }); return o; };
    s += G(T(24, 34, 'Activations', 'lg') + B(24, 178, N.act, 13, 'hist', 3) + T(24, 200, 'grid must reach 9.0: small values vanish'), 0);
    var sm = N.act.map(function (v, i) { return i === 3 ? v / 5 : v; });
    s += G(T(344, 34, 'Move: SmoothQuant', 'lg') + B(344, 178, sm, 13, 'k1', -1) + T(344, 200, 'channel ÷ 5 here, × 5 in the weights'), .5);
    s += G(T(24, 246, 'Spread: rotation', 'lg') + B(24, 372, N.rot, 13, 'k2', -1) + T(24, 394, 'same vector, largest value now ' + fx(N.rotMax)), 1);
    var o = ''; for (var b = 0; b < 4; b++) o += R(341 + b * 66, 262, 63, 112, b === 0 ? 'bad' : 'k3', 6);
    s += G(T(344, 246, 'Contain: block scales', 'lg') + o + N.act.map(function (v, i) { var bl = Math.floor(i / 4), m = Math.max.apply(null, N.act.slice(bl * 4, bl * 4 + 4).map(Math.abs)), hh = Math.abs(v) / m * 96; return R(346 + bl * 66 + (i % 4) * 14, 370 - hh, 11, hh, 'stair', 2); }).join('') + T(344, 394, 'each block fills its own range'), 1.5);
    return s;
  });

  // ======================================================== III — less work
  add('sparsity', 2, 'Same zeros, different speed', '50 % removed', function () {
    var K = [['Scattered', 'best accuracy', 'GPU speed: 1×', function (i, j) { return ((i * 7 + j * 5 + (i * j) % 3) % 11) < 5.4; }], ['2:4 pattern', 'close behind', 'NVIDIA tensor cores: up to 2×', function (i, j) { return [[0, 1], [1, 3], [0, 2], [2, 3], [1, 2]][(i * 3 + (j >> 2)) % 5].indexOf(j % 4) !== -1; }], ['Blocks', 'some loss', 'CPU, NPU: up to 2×', function (i, j) { return ((i >> 1) * 3 + (j >> 1)) % 2 === 0; }], ['Columns', 'needs retraining', 'any chip: 2×', function (i, j) { return [1, 2, 5, 6].indexOf(j) !== -1; }]], s = '';
    K.forEach(function (k, n) { var x = 24 + (n % 2) * 312, y = 34 + (n > 1 ? 196 : 0), o = T(x + 158, y + 22, k[0], 'lg') + T(x + 158, y + 46, k[1]) + T(x + 158, y + 74, k[2].split(': ')[0], '') + T(x + 158, y + 98, k[2].split(': ')[1], 'big'); for (var i = 0; i < 8; i++) for (var j = 0; j < 8; j++) o += R(x + j * 18, y + i * 18, 16, 16, k[3](i, j) ? 'none' : 'k3', 3); s += G(o, n * .35); });
    return s;
  });

  add('prune', 2, 'Channels come in groups', 'one residual block', function () {
    var s = '', col = function (x, n, lab, c) { var o = T(x + 24, 60, lab, 'mid h'); for (var i = 0; i < 8; i++) o += R(x, 74 + i * 30, 48, 24, i === 2 && c ? 'bad' : 'k3', 4); return o; };
    [['input', 40], ['conv 1', 176], ['conv 2', 312], ['sum', 448], ['next', 566]].forEach(function (c, i) { s += G(col(c[1] - 16, 8, c[0], i !== 1) + (i ? A(c[1] - 74, 194, c[1] - 22, 194) : ''), i * .15); });
    s += G(P('M48 322 C48 384 456 384 464 322', 'ac') + T(256, 392, 'shortcut: input and conv 2 are added, so their channels must match', 'mid'), .8);
    s += G(L(24, 146, 598, 146, 'bad dash') + T(320, 30, 'Remove channel 3 → input, conv 2, sum and next change together', 'mid h'), 1.1);
    return s;
  });

  add('recover', 2, 'The teacher knows more than the label', 'KL divergence', function () {
    var C = ['fox', 'dog', 'cat', 'truck'], t = P0.softmax([6, 4.4, 3.4, -.5], 1), T2 = P0.softmax([6, 4.4, 3.4, -.5], 2), s = '';
    var bars = function (x, y, p, cls) { return p.map(function (v, i) { return T(x, y + 14 + i * 24, C[i]) + R(x + 44, y + 2 + i * 24, Math.max(2, v * 130), 16, cls, 3); }).join(''); };
    s += G(box(24, 40, 170, 70, 'k2', 'Teacher', 'the original, FP32') + A(194, 75, 246, 75), 0) + G(T(260, 30, 'its full answer') + bars(260, 40, Array.from(T2), 'k2'), .4);
    s += G(box(24, 262, 170, 70, 'k1', 'Student', 'smaller, or 4-bit') + A(194, 297, 246, 297), .7) + G(T(260, 252, 'its answer so far') + bars(260, 262, [.5, .15, .15, .2], 'k1'), 1);
    s += G(A(478, 150, 478, 246, 'ac bold') + T(494, 188, 'make them', 'h') + T(494, 206, 'match', 'h'), 1.3);
    s += G(T(24, 172, 'A label would only say “fox”.', 'h') + T(24, 192, 'The teacher also says: a bit like a dog.'), .9);
    return s + G(T(24, 392, 'No labels needed. Any inputs from your domain will do.'), 1.6);
  });

  add('reshape', 2, 'One layer, three shapes', '3×3, 256 → 256 channels', function () {
    var C = N.conv, M = C.std, s = '', rows = [['Standard 3×3', C.std, 'k4', 'every output sees every input'], ['Low rank (64)', C.lr, 'k2', '3×3 into 64 channels, then 1×1 out'], ['Depthwise + pointwise', C.dw, 'k1', '3×3 per channel, then 1×1 to mix']];
    rows.forEach(function (r, i) { var y = 44 + i * 112; s += G(T(24, y, r[0], 'lg') + T(24, y + 20, r[3]) + R(24, y + 30, r[1] / M * 430, 36, r[2]) + T(24 + r[1] / M * 430 + 10, y + 54, r[1].toLocaleString('en-US') + (i ? '  (' + fx(M / r[1]) + '× fewer)' : ''), 'h'), i * .35); });
    return s + G(T(24, 390, 'multiplications per output pixel. Fewer operations, but watch the ranges when you quantize.'), 1.2);
  });

  add('dynamic', 2, 'Decide while running', 'no retraining for three of four', function () {
    var s = '', i;
    s += G(T(24, 34, 'Exit early', 'lg'), 0); for (i = 0; i < 8; i++) s += G(R(24 + i * 32, 48, 26, 60, i < 4 ? 'k4' : 'none'), i * .05); s += G(T(24, 130, 'sure after 4 of 8 layers'), .4) + G(L(150, 42, 150, 114, 'ac bold'), .4);
    s += G(T(344, 34, 'Merge tokens', 'lg'), .6); for (i = 0; i < 12; i++) s += G(R(344 + (i % 6) * 28, 48 + Math.floor(i / 6) * 30, 24, 26, i % 3 === 0 ? 'k3' : 'k3 soft', 4), .6 + i * .03); s += G(A(518, 78, 548, 78, 'ac') + [0, 1, 2, 3].map(function (k) { return R(558 + (k % 2) * 28, 48 + (k >> 1) * 30, 24, 26, 'k3', 4); }).join('') + T(344, 130, '12 image tokens become 4'), 1);
    s += G(T(24, 206, 'Reuse features', 'lg'), 1.2); for (i = 0; i < 8; i++) s += G(R(24 + i * 32, 220, 26, 60, i % 3 === 0 ? 'k2' : 'none'), 1.2 + i * .04); s += G(T(24, 302, 'diffusion: full work every third step'), 1.5);
    s += G(T(344, 206, 'Guess and check', 'lg'), 1.8); ['the', 'cat', 'sat', 'in', 'a'].forEach(function (w, k) { s += G(R(344 + k * 52, 222, 46, 30, k < 3 ? 'k1' : k === 3 ? 'bad' : 'none', 5) + T(367 + k * 52, 242, w, 'mid h'), 1.8 + k * .1); }); s += G(T(344, 280, 'small model guesses, large one checks') + T(344, 300, 'three words for one pass'), 2.3);
    return s + G(T(24, 372, 'The first three are approximations: measure what they cost you.') + T(24, 392, 'Guess and check gives exactly the large model’s output.'), 2.5);
  });

  // ===================================================== IV — two worlds
  add('worlds', 3, 'Where each family breaks', 'one scale, very different sizes', function () {
    var s = '', i, r = P0.rng(5);
    s += G(T(24, 34, 'CNN: the weights', 'lg') + T(24, 54, 'range of each depthwise channel after folding'), 0); for (i = 0; i < 16; i++) { var v = Math.pow(10, -2 * i / 15) * 96 * (.8 + .4 * r()); s += G(R(24 + i * 17, 172 - v, 14, v, i < 3 ? 'bad' : 'k3', 2), i * .04); } s += L(24, 172, 296, 172);
    s += G(T(344, 34, 'LLM: the activations', 'lg') + T(344, 54, 'size of each channel'), .7); for (i = 0; i < 16; i++) { var q = i === 5 || i === 11 ? 80 + 14 * r() : 3 + 7 * r(); s += G(R(344 + i * 17, 172 - q, 14, q, q > 50 ? 'bad' : 'k1', 2), .7 + i * .04); } s += L(344, 172, 616, 172);
    [['BatchNorm: folds away', 'LayerNorm: stays'], ['ReLU: never negative, mean shifts', 'GELU, SiLU: both signs'], ['Weights reused over the image', 'Weights read once per word'], ['Fix: per-channel, CLE, bias correction', 'Fix: smooth, rotate, block scales']].forEach(function (p, k) { var y = 200 + k * 50; s += G(R(24, y, 272, 38, 'k3', 7) + T(38, y + 24, p[0], 'ui') + R(344, y, 272, 38, 'k1', 7) + T(358, y + 24, p[1], 'ui'), 1.3 + k * .2); });
    return s;
  });

  add('unfold', 3, 'Image → patches → columns', 'conv = matrix product', function () {
    var s = '', i, j, n = 6, u = 28;
    for (i = 0; i < n; i++) for (j = 0; j < n; j++) s += R(24 + j * u, 70 + i * u, u - 2, u - 2, i < 3 && j < 3 ? 'k1' : i > 2 && j > 2 ? 'k3' : 'bx', 3);
    s = G(T(24, 54, 'feature map', 'h') + s, 0) + G('<rect x="22" y="68" width="' + (3 * u + 2) + '" height="' + (3 * u + 2) + '" rx="5" class="ac bold"/>', .3);
    s += G(A(204, 154, 250, 154, 'ac') + T(227, 142, 'unfold', 'mid'), .5);
    s += G(T(262, 96, 'the kernel, flattened:', 'h') + (function () { var o = ''; for (i = 0; i < 4; i++) for (j = 0; j < 9; j++) o += R(262 + j * 16, 110 + i * 22, 14, 20, 'k4', 2); return o; })() + T(262, 218, 'one row per output'), .7);
    var c = ''; for (j = 0; j < 8; j++) for (i = 0; i < 9; i++) c += R(456 + j * 17, 62 + i * 21, 15, 19, j === 0 ? 'k1' : j === 7 ? 'k3' : 'bx', 2);
    s += G(T(424, 160, '×', 'big') + T(456, 48, 'patches, one per column', 'h') + c, 1.1);
    s += G(R(24, 288, 592, 100, 'acb', 10) + T(44, 318, 'Now it is a linear layer, so the LLM toolbox applies', 'lg') + T(44, 344, 'GPTQ, AWQ, Wanda and SparseGPT need only weights and layer inputs.', 'ui') + T(44, 366, 'Depthwise layer: one 9 × 9 problem per channel instead of one large one.', 'ui'), 1.6);
    return s;
  });

  add('cnngptq', 3, 'Four-bit weights on two CNNs', 'agreement with FP32 · 1,000 images', function () {
    var s = '', M = [['resnet18', 'ResNet-18'], ['mobilenetv2', 'MobileNetV2']], K = [['rtn', 'nearest rounding', 'bad'], ['bc', '+ bias correction', 'k4'], ['gptq', 'GPTQ', 'k1'], ['gptqbc', 'GPTQ + bias corr.', 'acb']];
    M.forEach(function (m, a) { var y0 = 34 + a * 192; s += G(T(24, y0, m[1], 'lg'), a * .8); K.forEach(function (k, i) { var v = (N.cx[m[0]] || {})[k[0]] || 0, y = y0 + 14 + i * 36; s += G(T(24, y + 20, k[1]) + R(160, y, 400, 28, 'none', 4) + R(160, y, 4 * v, 28, k[2], 4) + T(160 + 4 * v + 8, y + 20, fx(v) + ' %', 'h halo'), a * .8 + .2 + i * .18); }); });
    return s + G(T(24, 408, 'W4, per output channel; first and last layer 8-bit; activations untouched. Imagenette images.'), 2);
  });

  add('lineage', 3, 'The family tree', '1993 → 2026', function () {
    var F = [['OBS  1993', 'OBQ  2022', 'GPTQ  2022'], ['', 'CLE  2019', 'SmoothQuant, AWQ  2022–23'], ['', 'AdaRound  2020', 'AutoRound  2023'], ['', 'ZeroQ  2020', 'LLM-QAT: own text  2023'], ['Binary nets  2016', 'XNOR, ReActNet  2020', 'BitNet  2023–24'], ['', 'Channel pruning  2017', 'Minitron  2024']], s = '';
    s += T(24, 30, 'before', 'h') + T(196, 30, 'CNNs', 'h') + T(404, 30, 'language models', 'h');
    F.forEach(function (f, i) { var y = 42 + i * 48; s += G((f[0] ? R(24, y, 136, 36, 'bx', 7) + T(92, y + 23, f[0], 'mid ui') + A(160, y + 18, 192, y + 18) : '') + R(196, y, 164, 36, 'k3', 7) + T(278, y + 23, f[1], 'mid ui') + A(360, y + 18, 400, y + 18, 'ac') + R(404, y, 212, 36, 'k1', 7) + T(510, y + 23, f[2], 'mid ui'), i * .2); });
    s += G(R(24, 344, 592, 58, 'acb', 9) + T(44, 368, 'And back again', 'h') + T(44, 388, 'GPTQ, KL-only distillation (QAD), block scales and SparseGPT now run on CNNs', 'ui'), 1.5);
    return s;
  });

  // ==================================================== V — put it together
  add('order', 4, 'Ten stages', 'sort by stage, then check pairs', function () {
    var D = [['0', 'design'], ['1', 'structural'], ['2', 'recovery'], ['3', 'graph prep'], ['4', 'transform'], ['5', 'sparsify'], ['6', 'quantize'], ['7', 'train-aware'], ['8', 'compile'], ['9', 'runtime']], c = ['k4', 'k3', 'k2', 'k5', 'k1', 'k3', 'k1', 'k2', 'k5', 'k4'], ex = ['depthwise, GQA', 'cut channels', 'distillation', 'fold BatchNorm', 'CLE, rotations', '2:4 masks', 'GPTQ, NVFP4', 'QAT, QAD', 'fusion', 'speculation'], s = '';
    D.forEach(function (d, i) { var x = 24 + (i % 5) * 120, y = i < 5 ? 56 : 214; s += G(R(x, y, 108, 96, c[i], 9) + T(x + 12, y + 28, d[0], 'big') + T(x + 12, y + 56, d[1], 'h') + T(x + 12, y + 78, ex[i], '') + (i % 5 < 4 ? A(x + 108, y + 48, x + 119, y + 48) : ''), i * .13); });
    s += G(P('M558 152 C558 190 78 172 78 210', 'ln thin'), .6);
    return s + G(T(24, 358, 'Prune after quantizing, and you rank noise.', 'h') + T(24, 382, 'Calibrate before folding, and you measure a tensor that will not exist.', 'h'), 1.5);
  });

  add('fuse', 4, 'Before and after the compiler', 'same math, fewer memory trips', function () {
    var K = ['Conv', 'BatchNorm', 'Add', 'ReLU', 'Quantize'], s = '';
    s += T(24, 40, 'As written: 5 kernels, 5 trips to memory', 'lg');
    K.forEach(function (k, i) { var x = 24 + i * 122; s += G(box(x, 58, 100, 48, 'k5', k) + A(x + 50, 106, x + 50, 146) + R(x + 6, 150, 88, 24, 'bx', 4) + T(x + 50, 167, 'memory', 'mid sm'), i * .15); });
    s += G(A(320, 186, 320, 236, 'ac bold') + T(336, 216, 'fold, then fuse', 'h'), .9);
    s += T(24, 262, 'As compiled: 1 kernel, 1 trip', 'lg') + G(R(24, 278, 592, 58, 'acb', 10) + T(320, 304, 'Conv + Add + ReLU + Quantize', 'mid lg') + T(320, 324, 'BatchNorm is already inside the weights', 'mid'), 1.2) + G(A(320, 336, 320, 366, 'ac') + R(276, 370, 88, 24, 'bx', 4) + T(320, 387, 'memory', 'mid sm'), 1.4);
    return s;
  });

  add('silicon', 4, 'Two ways to use silicon', 'time runs to the right', function () {
    var c = ['k1', 'k2', 'k3', 'k4'], s = '', w = [60, 34, 46, 24], x, i, k;
    s += T(24, 36, 'NPU: one engine, layers take turns', 'lg'); x = 90; s += T(24, 76, 'engine'); for (k = 0; k < 3; k++) for (i = 0; i < 4; i++) { s += G(R(x, 54, w[i] - 2, 36, c[i], 4), .1 + k * .2 + i * .05); x += w[i]; }
    s += G(T(90, 112, 'image 1') + T(254, 112, 'image 2') + T(418, 112, 'image 3'), .8);
    s += T(24, 168, 'Dataflow: one engine per layer, all busy', 'lg');
    for (i = 0; i < 4; i++) { s += T(24, 204 + i * 38, 'layer ' + (i + 1)); for (k = 0; k < 7; k++) { var xx = 90 + i * 32 + k * 64; if (xx + 60 < 622) s += G(R(xx, 182 + i * 38, i === 0 ? 60 : w[i], 28, c[i], 4), .9 + k * .1 + i * .06); } }
    s += G(L(154, 178, 154, 330, 'ac dash') + L(218, 178, 218, 330, 'ac dash') + T(226, 348, 'one result per interval, set by the slowest layer', 'acc'), 1.9);
    return s + G(T(24, 384, 'NPU: make each layer fit the buffer.', 'h') + T(24, 404, 'Dataflow: speed up the slowest layer, save bits on the others.', 'h'), 2.1);
  });

  add('measure', 4, 'The loop', 'usually two trips', function () {
    var B = [[220, 20, 200, 62, 'k5', 'Apply one step', 'from your plan'], [420, 158, 200, 72, 'k1', 'Compare with original', 'KL, task score, latency'], [220, 318, 200, 62, 'k4', 'Find the worst layer', 'give it more bits'], [20, 158, 200, 72, 'acb', 'Within budget?', 'yes: ship it']], s = '';
    B.forEach(function (b, i) { s += G(box(b[0], b[1], b[2], b[3], b[4], b[5], b[6]), i * .3); });
    s += G(P('M420 52 C500 52 520 90 520 150', 'ac') + P('M514 143L520 155L527 143', 'ac'), .3) + G(P('M420 194 L228 194', 'ac') + P('M237 188L225 194L237 200', 'ac'), .6) + G(P('M120 230 C120 320 160 348 212 348', 'ac') + P('M203 341L216 348L204 355', 'ac') + T(104, 290, 'no', 'h end'), .9) + G(P('M320 318 L320 90', 'ln dash') + P('M314 100L320 87L326 100', 'ln') + T(332, 150, 'again', ''), 1.2);
    return s;
  });

  add('compound', 4, 'Gains on different costs multiply', '70 B on one B200, one user', function () {
    var K = [['Start: BF16', 'k5'], ['Prune to 70 %, distil', 'k3'], ['Store in NVFP4', 'k1'], ['Add a drafter', 'acb']], g = N.gain, s = '';
    K.forEach(function (k, i) { var y = 40 + i * 84, w = g[i] / g[3] * 430; s += G(T(24, y, k[0], 'lg') + R(24, y + 12, w, 38, k[1]) + T(24 + w + 10, y + 38, Math.round(g[i]) + ' words/s' + (i ? '  (' + fx(g[i] / g[0]) + '×)' : ''), 'h'), i * .35); });
    return s + G(T(24, 396, 'Upper bound from memory bandwidth, counting one token as one word.'), 1.6);
  });

  add('path', 4, 'Four common paths', 'start where you are', function () {
    var K = [['I serve an LLM', ['7', '8', '11', '17', '20'], 'k1'], ['I ship a CNN on a device', ['6', '24', '10', '18', '19'], 'k3'], ['I know one world, want the other', ['23', '6', '7', '14', '24'], 'k2'], ['I am new to all of this', ['1', '2', '3', '4', '6'], 'k4']], s = '';
    K.forEach(function (k, i) { var y = 34 + i * 92; s += G(T(24, y, k[0], 'lg'), i * .3); k[1].forEach(function (c, j) { var x = 24 + j * 118; s += G(R(x, y + 12, 92, 40, k[2], 20) + T(x + 46, y + 37, 'Chapter ' + c, 'mid h') + (j < 4 ? A(x + 92, y + 32, x + 116, y + 32) : ''), i * .3 + j * .08); }); });
    return s + G(T(24, 402, 'All of them end in Chapter 22: prove that it worked.', 'h'), 1.6);
  });

  var byId = {}; S.forEach(function (x) { byId[x.id] = x; });
  var BP = { ACTS: ACTS, S: S, byId: byId, esc: esc, N: N };
  if (typeof module !== 'undefined' && module.exports) module.exports = BP; else root.MOBP = BP;
})(typeof window !== 'undefined' ? window : this);
