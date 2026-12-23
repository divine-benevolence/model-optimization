/* ==========================================================================
   Model Optimization — labs
   Layer 1: pure functions (exported for Node: tools/test_labs.js).
   Layer 2: renderers registered in LABS[name], mounted on <div class="lab" data-lab="name">.
   ========================================================================== */
(function (root) {
  'use strict';

  // ================================================================ pure ==
  function rng(seed) { var a = seed >>> 0; return function () { a = (a + 0x6D2B79F5) >>> 0; var t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function randn(r) { var u = 0, v = 0; while (u === 0) u = r(); while (v === 0) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function laplace(r) { var u = r() - 0.5; return -Math.sign(u) * Math.log(1 - 2 * Math.abs(u)); }

  /** Draw n samples. kind: gauss | laplace | outlier (Gaussian bulk + a fraction of 20σ-scale outliers) | relu */
  function sample(kind, n, seed, frac) {
    var r = rng(seed || 1), out = new Float64Array(n), f = frac == null ? 0.001 : frac;
    for (var i = 0; i < n; i++) {
      var x;
      if (kind === 'laplace') x = laplace(r) / Math.SQRT2;
      else if (kind === 'relu') x = Math.max(0, randn(r));
      else if (kind === 'outlier') x = r() < f ? randn(r) * 12 : randn(r);
      else x = randn(r);
      out[i] = x;
    }
    return out;
  }

  /** Symmetric uniform quantize-dequantize with clipping value c and b bits (signed, levels −(2^(b−1)−1)…2^(b−1)−1). */
  function qSym(x, c, bits) {
    var qmax = Math.pow(2, bits - 1) - 1, s = c / qmax, q = Math.round(x / s);
    if (q > qmax) q = qmax; if (q < -qmax) q = -qmax;
    return q * s;
  }
  /** Asymmetric (affine) quantize-dequantize over [lo, hi] with b bits. */
  function qAsym(x, lo, hi, bits) {
    var n = Math.pow(2, bits) - 1, s = (hi - lo) / n || 1e-12, z = Math.round(-lo / s), q = Math.round(x / s) + z;
    if (q < 0) q = 0; if (q > n) q = n;
    return (q - z) * s;
  }
  function mseSym(xs, c, bits) { var e = 0; for (var i = 0; i < xs.length; i++) { var d = xs[i] - qSym(xs[i], c, bits); e += d * d; } return e / xs.length; }
  function sqnrDb(xs, xq) { var p = 0, e = 0; for (var i = 0; i < xs.length; i++) { p += xs[i] * xs[i]; var d = xs[i] - xq[i]; e += d * d; } return 10 * Math.log10(p / Math.max(e, 1e-30)); }
  function absmax(xs) { var m = 0; for (var i = 0; i < xs.length; i++) { var a = Math.abs(xs[i]); if (a > m) m = a; } return m; }
  function percentile(xs, p) { var a = Array.prototype.map.call(xs, Math.abs).sort(function (u, v) { return u - v; }); var k = Math.min(a.length - 1, Math.max(0, Math.ceil(p / 100 * a.length) - 1)); return a[k]; }

  /** Expected MSE of symmetric clipping at alpha for a Laplace(0, b) prior with M bits: clip noise 2b²e^(−α/b) + rounding α²/(3·4^M). */
  function aciqLaplaceMSE(alpha, b, bits) { return 2 * b * b * Math.exp(-alpha / b) + alpha * alpha / (3 * Math.pow(4, bits)); }
  function aciqGaussMSE(alpha, sigma, bits) {
    // two tails of E[(|x|−α)²]: (α²+σ²)·erfc(α/(σ√2)) − α·σ·√(2/π)·e^(−α²/2σ²)
    var t = (alpha * alpha + sigma * sigma) * erfc(alpha / (sigma * Math.SQRT2)) - alpha * sigma * Math.sqrt(2 / Math.PI) * Math.exp(-alpha * alpha / (2 * sigma * sigma));
    return t + alpha * alpha / (3 * Math.pow(4, bits));
  }
  function erfc(x) { // Abramowitz–Stegun 7.1.26, |err| < 1.5e-7
    var z = Math.abs(x), t = 1 / (1 + 0.3275911 * z);
    var y = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-z * z);
    return x >= 0 ? y : 2 - y;
  }
  function golden(f, lo, hi, it) { var g = (Math.sqrt(5) - 1) / 2, a = lo, b = hi, c = b - g * (b - a), d = a + g * (b - a); for (var i = 0; i < (it || 80); i++) { if (f(c) < f(d)) b = d; else a = c; c = b - g * (b - a); d = a + g * (b - a); } return (a + b) / 2; }
  /** ACIQ optimal α/b (Laplace) or α/σ (Gauss) for M bits — the paper's (M−1)-bit-per-side convention is M here. */
  function aciqRatio(prior, bits) {
    return prior === 'gauss' ? golden(function (a) { return aciqGaussMSE(a, 1, bits); }, 0.1, 12) : golden(function (a) { return aciqLaplaceMSE(a, 1, bits); }, 0.1, 30);
  }

  /** TensorRT-style KL calibration on |x|. Returns the clip threshold. nbins histogram bins, nq = quantized levels per side. */
  function klThreshold(xs, bits, nbins) {
    nbins = nbins || 1024; var nq = Math.pow(2, bits - 1), mx = absmax(xs) || 1, hist = new Float64Array(nbins), w = mx / nbins;
    // exact zeros (post-ReLU) are excluded: a spike in bin 0 otherwise drags the threshold toward 0
    for (var i = 0; i < xs.length; i++) { if (xs[i] === 0) continue; var k = Math.min(nbins - 1, Math.floor(Math.abs(xs[i]) / w)); hist[k]++; }
    var best = Infinity, bestI = nbins;
    for (var t = nq; t <= nbins; t++) {
      var P = new Float64Array(t); for (var j = 0; j < t; j++) P[j] = hist[j];
      var tail = 0; for (var j2 = t; j2 < nbins; j2++) tail += hist[j2]; P[t - 1] += tail;
      // quantize P into nq bins then expand back over the non-zero source bins
      var Q = new Float64Array(t), step = t / nq;
      for (var q = 0; q < nq; q++) {
        var a = Math.floor(q * step), b = Math.floor((q + 1) * step); if (q === nq - 1) b = t;
        // Q is built from the original bins (tail NOT folded in), as in TensorRT's calibrator
        var sum = 0, nz = 0; for (var u = a; u < b; u++) { sum += hist[u]; if (hist[u] > 0) nz++; }
        for (var u2 = a; u2 < b; u2++) Q[u2] = hist[u2] > 0 ? sum / nz : 0;
      }
      var sp = 0, sq = 0; for (var m = 0; m < t; m++) { sp += P[m]; sq += Q[m]; }
      var kl = 0; for (var m2 = 0; m2 < t; m2++) { if (P[m2] > 0) { var pp = P[m2] / sp, qq = Q[m2] / sq; kl += pp * Math.log(pp / Math.max(qq, 1e-9)); } }
      if (kl < best) { best = kl; bestI = t; }
    }
    return (bestI + 0.5) * w;
  }

  /** Clip threshold for a symmetric quantizer by method. */
  function calibrate(xs, method, bits, opt) {
    opt = opt || {};
    if (method === 'minmax') return absmax(xs);
    if (method === 'pct') return percentile(xs, opt.p || 99.99);
    if (method === 'mse') {
      var mx = absmax(xs), best = Infinity, bc = mx;
      for (var i = 1; i <= 100; i++) { var c = mx * i / 100, e = mseSym(xs, c, bits); if (e < best) { best = e; bc = c; } }
      return bc;
    }
    if (method === 'kl') return klThreshold(xs, bits, opt.nbins || 1024);
    if (method === 'aciq') { // Laplace fit: b = mean |x − μ|
      var mu = 0, k; for (k = 0; k < xs.length; k++) mu += xs[k]; mu /= xs.length;
      var b = 0; for (k = 0; k < xs.length; k++) b += Math.abs(xs[k] - mu); b /= xs.length;
      return aciqRatio('laplace', bits) * b;
    }
    return absmax(xs);
  }

  // ------------------------------------------------------- number formats
  /** All non-negative values of a minifloat with e exponent bits, m mantissa bits. opts: {bias, ieee (reserve top exponent), fn (E4M3FN: only S.1111.111 is NaN)}. */
  function minifloat(e, m, opts) {
    opts = opts || {}; var bias = opts.bias != null ? opts.bias : Math.pow(2, e - 1) - 1, vals = [], emax = Math.pow(2, e) - 1;
    for (var E = 0; E <= emax; E++) for (var M = 0; M < Math.pow(2, m); M++) {
      if (opts.ieee && E === emax) continue;
      if (opts.fn && E === emax && M === Math.pow(2, m) - 1) continue;
      var v = E === 0 ? Math.pow(2, 1 - bias) * (M / Math.pow(2, m)) : Math.pow(2, E - bias) * (1 + M / Math.pow(2, m));
      vals.push(v);
    }
    return vals;
  }
  var NF4 = [-1, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1];
  /** Decode an n-bit posit with es exponent bits (all 2^n patterns; NaR skipped). */
  function positValues(n, es) {
    var out = [], useed = Math.pow(2, Math.pow(2, es));
    for (var p = 0; p < (1 << n); p++) {
      if (p === 0) { out.push(0); continue; }
      if (p === (1 << (n - 1))) continue; // NaR
      var sign = (p >> (n - 1)) & 1, bitsv = sign ? ((-p) & ((1 << n) - 1)) : p, i = n - 2, first = (bitsv >> i) & 1, run = 0;
      while (i >= 0 && ((bitsv >> i) & 1) === first) { run++; i--; }
      i--; // skip terminating bit
      var k = first ? run - 1 : -run, ex = 0, nb = 0;
      for (var j = 0; j < es; j++) { ex <<= 1; if (i >= 0) { ex |= (bitsv >> i) & 1; i--; } }
      var frac = 1, fb = 0.5; while (i >= 0) { if ((bitsv >> i) & 1) frac += fb; fb /= 2; i--; nb++; }
      var v = Math.pow(useed, k) * Math.pow(2, ex) * frac; out.push(sign ? -v : v);
    }
    return out;
  }
  /** Representable values (both signs) for a named format. */
  function formatValues(name) {
    var pos, i;
    switch (name) {
      case 'int4': pos = []; for (i = -8; i <= 7; i++) pos.push(i); return pos;
      case 'int8': pos = []; for (i = -128; i <= 127; i++) pos.push(i); return pos;
      case 'fp4': pos = minifloat(2, 1, {}); break;               // E2M1, no inf/NaN
      case 'fp6e2m3': pos = minifloat(2, 3, {}); break;
      case 'fp6e3m2': pos = minifloat(3, 2, {}); break;
      case 'e4m3': pos = minifloat(4, 3, { fn: true }); break;    // max 448
      case 'e5m2': pos = minifloat(5, 2, { ieee: true }); break;  // max 57344
      case 'nf4': return NF4.slice();
      case 'posit8': return positValues(8, 0);
      case 'posit8e1': return positValues(8, 1);
      case 'log4': pos = [0]; for (i = -6; i <= 0; i++) pos.push(Math.pow(2, i)); break;
      default: return [];
    }
    var all = {}; pos.forEach(function (v) { all[v] = 1; all[-v] = 1; });
    return Object.keys(all).map(Number).sort(function (a, b) { return a - b; });
  }
  function formatStats(vals) {
    var pos = vals.filter(function (v) { return v > 0; });
    var mx = Math.max.apply(null, pos), mn = Math.min.apply(null, pos);
    return { count: vals.length, max: mx, minPos: mn, rangeDb: 20 * Math.log10(mx / mn), binades: Math.log2(mx / mn) };
  }
  /** Round to the nearest representable value in a sorted table. */
  function roundTo(table, x) { var lo = 0, hi = table.length - 1; if (x <= table[0]) return table[0]; if (x >= table[hi]) return table[hi]; while (hi - lo > 1) { var mid = (lo + hi) >> 1; if (table[mid] <= x) lo = mid; else hi = mid; } return (x - table[lo] <= table[hi] - x) ? table[lo] : table[hi]; }
  var FP4 = formatValues('fp4'), E4M3 = formatValues('e4m3');

  // ------------------------------------------------- effective bits / memory
  /** Bits per weight: element bits + per-group metadata + per-super-block metadata. */
  function effBits(cfg) {
    var b = cfg.elem;
    if (cfg.group) b += ((cfg.scale || 0) + (cfg.zero || 0)) / cfg.group;
    if (cfg.super) b += (cfg.superBits || 0) / cfg.super;
    return b;
  }
  var BPW_PRESETS = {
    bf16: { label: 'BF16', elem: 16 },
    fp8: { label: 'FP8 E4M3, per-channel', elem: 8 },
    int8: { label: 'INT8 per-channel', elem: 8 },
    q8_0: { label: 'GGUF Q8_0', elem: 8, group: 32, scale: 16 },
    mxfp8: { label: 'MXFP8 (E8M0 / 32)', elem: 8, group: 32, scale: 8 },
    int4g128: { label: 'INT4 g128 + FP16 scale + 4-bit zero', elem: 4, group: 128, scale: 16, zero: 4 },
    int4g32: { label: 'INT4 g32 + FP16 scale', elem: 4, group: 32, scale: 16 },
    q4k: { label: 'GGUF Q4_K (super-block 256)', elem: 4, group: 32, scale: 12, super: 256, superBits: 32 },
    nvfp4: { label: 'NVFP4 (E4M3 / 16 + FP32 / tensor)', elem: 4, group: 16, scale: 8 },
    mxfp4: { label: 'MXFP4 (E8M0 / 32)', elem: 4, group: 32, scale: 8 },
    int3g128: { label: 'INT3 g128 + FP16 scale', elem: 3, group: 128, scale: 16, zero: 3 },
    ternary: { label: 'Ternary 2-bit packed (BitNet)', elem: 2 },
    ternary158: { label: 'Ternary ideal (log₂3)', elem: Math.log2(3) }
  };
  function modelBytes(params, bpw) { return params * bpw / 8; }

  // ----------------------------------------------------------- granularity
  /** Weight matrix rows×cols whose row (output-channel) scales vary log-uniformly over `spread` decades, with optional outlier columns. */
  function makeW(rows, cols, spread, seed, outCols) {
    var r = rng(seed || 7), W = [];
    for (var i = 0; i < rows; i++) {
      var s = Math.pow(10, spread * (r() - 0.5)), row = new Float64Array(cols);
      for (var j = 0; j < cols; j++) row[j] = randn(r) * s * ((outCols && j % 61 === 5) ? 6 : 1);
      W.push(row);
    }
    return W;
  }
  /** Quantize W at b bits with granularity tensor|channel|group(g), symmetric absmax. Returns {mse, sqnr, bpw}. */
  function quantGran(W, bits, gran, g, scaleBits) {
    var rows = W.length, cols = W[0].length, p = 0, e = 0, nScales = 0, i, j;
    var tensorMax = 0; for (i = 0; i < rows; i++) tensorMax = Math.max(tensorMax, absmax(W[i]));
    for (i = 0; i < rows; i++) {
      var rowMax = absmax(W[i]);
      for (j = 0; j < cols; j++) {
        var c;
        if (gran === 'tensor') c = tensorMax;
        else if (gran === 'channel') c = rowMax;
        else { var a = Math.floor(j / g) * g, m = 0; for (var k = a; k < Math.min(cols, a + g); k++) m = Math.max(m, Math.abs(W[i][k])); c = m; }
        var x = W[i][j], d = x - qSym(x, c || 1e-12, bits); p += x * x; e += d * d;
      }
    }
    nScales = gran === 'tensor' ? 1 : gran === 'channel' ? rows : rows * Math.ceil(cols / g);
    return { mse: e / (rows * cols), sqnr: 10 * Math.log10(p / e), bpw: bits + nScales * (scaleBits || 16) / (rows * cols) };
  }

  // ------------------------------------------------------------- packing
  /** Layout of n-bit values in w-bit words. mode: dense (values may straddle words) | aligned (no straddling) | planes (bit-planes). */
  function packLayout(bits, word, mode, count) {
    count = count || 1024;
    if (mode === 'aligned') { var per = Math.floor(word / bits), words = Math.ceil(count / per); return { perWord: per, words: words, efficiency: per * bits / word, straddle: 0, opsPerValue: 2 }; }
    if (mode === 'planes') { var wpp = Math.ceil(count / word); return { perWord: word, words: wpp * bits, efficiency: count * bits / (wpp * bits * word), straddle: 0, opsPerValue: 2 * bits }; }
    var totalBits = count * bits, wordsD = Math.ceil(totalBits / word), st = 0;
    for (var i = 0; i < count; i++) { var s = i * bits, e = s + bits - 1; if (Math.floor(s / word) !== Math.floor(e / word)) st++; }
    return { perWord: word / bits, words: wordsD, efficiency: totalBits / (wordsD * word), straddle: st / count, opsPerValue: 2 + 3 * st / count };
  }
  /** Bit-serial dot product cost in AND+popcount passes. */
  function bitSerialPasses(wbits, abits) { return wbits * abits; }

  // ----------------------------------------------------------------- GPTQ
  function matmulT(A, B) { // A (r×k) · B (k×n) using arrays of rows
    var r = A.length, k = B.length, n = B[0].length, C = [];
    for (var i = 0; i < r; i++) { var row = new Float64Array(n); for (var t = 0; t < k; t++) { var a = A[i][t]; if (a !== 0) { var bt = B[t]; for (var j = 0; j < n; j++) row[j] += a * bt[j]; } } C.push(row); }
    return C;
  }
  function cholesky(A) { // lower L with A = L·Lᵀ
    var n = A.length, L = []; for (var i = 0; i < n; i++) L.push(new Float64Array(n));
    for (var i2 = 0; i2 < n; i2++) for (var j = 0; j <= i2; j++) {
      var s = A[i2][j]; for (var k = 0; k < j; k++) s -= L[i2][k] * L[j][k];
      L[i2][j] = i2 === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j][j];
    }
    return L;
  }
  function invSPD(A) { // inverse of symmetric positive-definite A via Cholesky
    var n = A.length, L = cholesky(A), Li = []; for (var i = 0; i < n; i++) Li.push(new Float64Array(n));
    for (var c = 0; c < n; c++) for (var r = c; r < n; r++) { var s = r === c ? 1 : 0; for (var k = c; k < r; k++) s -= L[r][k] * Li[k][c]; Li[r][c] = s / L[r][r]; }
    var Inv = []; for (var a = 0; a < n; a++) { var row = new Float64Array(n); for (var b = 0; b < n; b++) { var s2 = 0; for (var k2 = Math.max(a, b); k2 < n; k2++) s2 += Li[k2][a] * Li[k2][b]; row[b] = s2; } Inv.push(row); }
    return Inv;
  }
  /** Toy layer: W (rows×cols), calibration X (cols×n) with correlated features and a few loud channels. */
  function makeLayer(rows, cols, n, seed) {
    var r = rng(seed || 3), W = [], X = [], i, j;
    for (i = 0; i < rows; i++) { var w = new Float64Array(cols); for (j = 0; j < cols; j++) w[j] = randn(r) * 0.5; W.push(w); }
    var base = []; for (var f = 0; f < 8; f++) { var b = new Float64Array(n); for (var t = 0; t < n; t++) b[t] = randn(r); base.push(b); }
    for (j = 0; j < cols; j++) {
      var x = new Float64Array(n), mix = []; for (var f2 = 0; f2 < 8; f2++) mix.push(randn(r));
      var gain = (j % 13 === 0) ? 4 : 1;
      for (var t2 = 0; t2 < n; t2++) { var v = 0.3 * randn(r); for (var f3 = 0; f3 < 8; f3++) v += mix[f3] * base[f3][t2] * 0.35; x[t2] = v * gain; }
      X.push(x);
    }
    return { W: W, X: X };
  }
  function rowScales(W, bits) { return W.map(function (row) { return absmax(row) / (Math.pow(2, bits - 1) - 1); }); }
  function quantCol(v, s, bits) { var qm = Math.pow(2, bits - 1) - 1, q = Math.round(v / s); if (q > qm) q = qm; if (q < -qm) q = -qm; return q * s; }
  /** Relative output error ‖(W−Q)X‖² / ‖WX‖². */
  function outErr(W, Q, X) {
    var D = W.map(function (row, i) { var d = new Float64Array(row.length); for (var j = 0; j < row.length; j++) d[j] = row[j] - Q[i][j]; return d; });
    var Y = matmulT(W, X), E = matmulT(D, X), p = 0, e = 0;
    for (var i = 0; i < Y.length; i++) for (var t = 0; t < Y[i].length; t++) { p += Y[i][t] * Y[i][t]; e += E[i][t] * E[i][t]; }
    return e / p;
  }
  function rtn(W, bits) { var s = rowScales(W, bits); return W.map(function (row, i) { return Array.prototype.map.call(row, function (v) { return quantCol(v, s[i], bits); }); }); }
  /** GPTQ with per-row scales fixed from the original W. upto = number of columns processed (rest left in FP). Returns Q (rows×cols). */
  function gptq(W, X, bits, damp, upto) {
    var rows = W.length, cols = W[0].length, n = X[0].length, H = [], i, j, k;
    for (i = 0; i < cols; i++) { var h = new Float64Array(cols); for (j = 0; j < cols; j++) { var s = 0; for (var t = 0; t < n; t++) s += X[i][t] * X[j][t]; h[j] = 2 * s / n; } H.push(h); }
    var mean = 0; for (i = 0; i < cols; i++) mean += H[i][i]; mean /= cols;
    for (i = 0; i < cols; i++) H[i][i] += (damp == null ? 0.01 : damp) * mean;
    var Hinv = invSPD(H), L = cholesky(Hinv), U = []; // U = Lᵀ (upper Cholesky of H⁻¹)
    for (i = 0; i < cols; i++) { var u = new Float64Array(cols); for (j = 0; j < cols; j++) u[j] = L[j][i]; U.push(u); }
    var sc = rowScales(W, bits), Wc = W.map(function (r) { return Float64Array.from(r); }), Q = W.map(function (r) { return Float64Array.from(r); });
    var lim = upto == null ? cols : upto;
    for (j = 0; j < lim; j++) {
      for (i = 0; i < rows; i++) {
        var w = Wc[i][j], q = quantCol(w, sc[i], bits); Q[i][j] = q;
        var err = (w - q) / U[j][j];
        for (k = j + 1; k < cols; k++) Wc[i][k] -= err * U[j][k];
      }
    }
    for (i = 0; i < rows; i++) for (k = lim; k < cols; k++) Q[i][k] = Wc[i][k];
    return Q;
  }

  // ------------------------------------------------------------- rotation
  /** In-place normalised fast Walsh–Hadamard transform (length must be a power of 2). */
  function fwht(v) {
    var a = Float64Array.from(v), n = a.length;
    for (var h = 1; h < n; h *= 2) for (var i = 0; i < n; i += 2 * h) for (var j = i; j < i + h; j++) { var x = a[j], y = a[j + h]; a[j] = x + y; a[j + h] = x - y; }
    var s = 1 / Math.sqrt(n); for (var k = 0; k < n; k++) a[k] *= s;
    return a;
  }
  function kurtosis(v) { var n = v.length, m = 0, i; for (i = 0; i < n; i++) m += v[i]; m /= n; var m2 = 0, m4 = 0; for (i = 0; i < n; i++) { var d = v[i] - m; m2 += d * d; m4 += d * d * d * d; } m2 /= n; m4 /= n; return m4 / (m2 * m2); }
  /** Quantize a vector: int4 per-vector absmax | nvfp4 (E2M1, E4M3 scale per 16) | mxfp4 (E2M1, power-of-two scale per 32). */
  function quantVec(v, scheme) {
    var out = new Float64Array(v.length), i, j;
    if (scheme === 'int4') { var c = absmax(v); for (i = 0; i < v.length; i++) out[i] = qSym(v[i], c || 1e-12, 4); return out; }
    var B = scheme === 'nvfp4' ? 16 : 32;
    for (i = 0; i < v.length; i += B) {
      var m = 0; for (j = i; j < Math.min(v.length, i + B); j++) m = Math.max(m, Math.abs(v[j]));
      var s;
      if (scheme === 'nvfp4') s = roundTo(E4M3, m / 6) || 1e-12;          // scale stored in FP8 E4M3 (tensor-level FP32 scale omitted)
      else s = Math.pow(2, Math.ceil(Math.log2((m || 1e-12) / 6)));        // E8M0, rounded up so max fits
      for (j = i; j < Math.min(v.length, i + B); j++) out[j] = roundTo(FP4, v[j] / s) * s;
    }
    return out;
  }

  // ------------------------------------------------------------------- KD
  function softmax(z, T) { var m = -Infinity, i; for (i = 0; i < z.length; i++) m = Math.max(m, z[i] / T); var e = z.map(function (x) { return Math.exp(x / T - m); }), s = e.reduce(function (a, b) { return a + b; }, 0); return e.map(function (x) { return x / s; }); }
  function kl(p, q) { var s = 0; for (var i = 0; i < p.length; i++) if (p[i] > 0) s += p[i] * Math.log(p[i] / Math.max(q[i], 1e-30)); return s; }
  function entropy(p) { var s = 0; for (var i = 0; i < p.length; i++) if (p[i] > 0) s -= p[i] * Math.log(p[i]); return s; }

  // ------------------------------------------------------------- sparsity
  function makeMag(n, seed) { var r = rng(seed || 11), M = []; for (var i = 0; i < n; i++) { var row = [], rs = 0.5 + r() * 1.5; for (var j = 0; j < n; j++) { var cs = (j % 5 === 0) ? 1.8 : 1; row.push(randn(r) * rs * cs); } M.push(row); } return M; }
  /** Mask for pattern: unstructured(s) | nm(N,M) | block(b, s) | channel(s). Returns {mask, sparsity, energy, metaBitsPerKept}. */
  function sparsityMask(W, pattern, opt) {
    opt = opt || {}; var n = W.length, m = W[0].length, mask = W.map(function (r) { return r.map(function () { return 0; }); }), i, j;
    var s = opt.s == null ? 0.5 : opt.s;
    if (pattern === 'unstructured') {
      var all = []; for (i = 0; i < n; i++) for (j = 0; j < m; j++) all.push([Math.abs(W[i][j]), i, j]);
      all.sort(function (a, b) { return b[0] - a[0]; });
      var keep = Math.round((1 - s) * n * m); for (var k = 0; k < keep; k++) mask[all[k][1]][all[k][2]] = 1;
    } else if (pattern === 'nm') {
      var N = opt.N || 2, M = opt.M || 4;
      for (i = 0; i < n; i++) for (j = 0; j < m; j += M) { var g = []; for (var t = j; t < j + M; t++) g.push([Math.abs(W[i][t]), t]); g.sort(function (a, b) { return b[0] - a[0]; }); for (var u = 0; u < N; u++) mask[i][g[u][1]] = 1; }
    } else if (pattern === 'block') {
      var b = opt.b || 4, blocks = [];
      for (i = 0; i < n; i += b) for (j = 0; j < m; j += b) { var e = 0; for (var a = i; a < i + b; a++) for (var c = j; c < j + b; c++) e += W[a][c] * W[a][c]; blocks.push([e, i, j]); }
      blocks.sort(function (x, y) { return y[0] - x[0]; });
      var kb = Math.round((1 - s) * blocks.length);
      for (var q = 0; q < kb; q++) for (var a2 = blocks[q][1]; a2 < blocks[q][1] + b; a2++) for (var c2 = blocks[q][2]; c2 < blocks[q][2] + b; c2++) mask[a2][c2] = 1;
    } else if (pattern === 'channel') {
      var rowsE = W.map(function (r, idx) { return [r.reduce(function (acc, x) { return acc + x * x; }, 0), idx]; }).sort(function (x, y) { return y[0] - x[0]; });
      var kr = Math.round((1 - s) * n); for (var z = 0; z < kr; z++) for (j = 0; j < m; j++) mask[rowsE[z][1]][j] = 1;
    }
    var tot = 0, kept = 0, cnt = 0;
    for (i = 0; i < n; i++) for (j = 0; j < m; j++) { var w2 = W[i][j] * W[i][j]; tot += w2; if (mask[i][j]) { kept += w2; cnt++; } }
    var meta = { unstructured: m * n / Math.max(cnt, 1), nm: Math.ceil(Math.log2(opt.M || 4)), block: (n * m / Math.pow(opt.b || 4, 2)) / Math.max(cnt, 1), channel: 0 }[pattern];
    return { mask: mask, sparsity: 1 - cnt / (n * m), energy: kept / tot, metaBitsPerKept: meta };
  }

  // ------------------------------------------------------------- dataflow
  var NETS = {
    cnn: { label: 'ResNet-18-like CNN (224², 9 stages)', fill: 0.06, layers: [
      ['stem 7×7', 118, 0.009, 0.80], ['s1 conv×4', 462, 0.15, 0.80], ['s2a conv', 116, 0.11, 0.40], ['s2 conv×3', 347, 0.44, 0.40],
      ['s3a conv', 116, 0.44, 0.20], ['s3 conv×3', 347, 1.77, 0.20], ['s4a conv', 116, 1.77, 0.10], ['s4 conv×3', 347, 7.08, 0.10], ['fc', 0.5, 0.51, 0.001]] },
    mobile: { label: 'MobileNetV2-like (224², 8 stages)', fill: 0.06, layers: [
      ['stem', 11, 0.001, 0.40], ['b1–2', 40, 0.005, 0.30], ['b3–4', 55, 0.02, 0.15], ['b5–7', 50, 0.05, 0.08],
      ['b8–11', 70, 0.2, 0.04], ['b12–14', 70, 0.5, 0.03], ['b15–17', 50, 1.4, 0.015], ['head+fc', 15, 1.6, 0.001]] },
    tfm: { label: 'Tiny transformer (6 blocks, 256 tokens, d=512)', fill: 0.5, layers: [
      ['embed', 0, 4.1, 0.13], ['block 1', 1070, 3.15, 0.13], ['block 2', 1070, 3.15, 0.13], ['block 3', 1070, 3.15, 0.13],
      ['block 4', 1070, 3.15, 0.13], ['block 5', 1070, 3.15, 0.13], ['block 6', 1070, 3.15, 0.13], ['head', 262, 1.0, 0.001]] }
  };
  /**
   * Schedule a network. layers: [name, MMACs, weightMB(at 8-bit), actOutMB(at 8-bit)].
   * hw: {macs: MACs/cycle total, ghz, sramMB, bwGBs, wbits, abits, lut (MACs scale with 64/(wb·ab) on LUT fabrics)}.
   */
  function schedule(layers, hw) {
    var wf = hw.wbits / 8, af = hw.abits / 8, totalW = 0, i;
    layers.forEach(function (l) { totalW += l[2] * wf; });
    var cyc = 1e9 * hw.ghz, macsEff = hw.macs * (hw.lut ? 64 / (hw.wbits * hw.abits) : 1);
    // NPU overlay: one array, layer after layer. Weights stream from DRAM unless all fit on chip.
    var resident = totalW <= hw.sramMB * 0.7, npu = [], tNpu = 0, dramNpu = 0;
    layers.forEach(function (l) {
      var tc = l[1] * 1e6 / (hw.macs * 0.75) / cyc;                      // 75 % array utilisation
      var bytes = (resident ? 0 : l[2] * wf * 1e6) + (l[3] * af * 1e6 > hw.sramMB * 0.3e6 ? 2 * l[3] * af * 1e6 : 0);
      var tm = bytes / (hw.bwGBs * 1e9), t = Math.max(tc, tm);
      npu.push({ name: l[0], t: t, bound: tm > tc ? 'memory' : 'compute' }); tNpu += t; dramNpu += bytes;
    });
    // Spatial dataflow: MACs split in proportion to work; every layer resident; stages pipelined.
    // Layers stream: a stage starts once `fill` of its input has arrived (line buffers for convs,
    // most of the sequence for attention), so latency ≈ II + Σ fill·tᵢ rather than Σ tᵢ.
    var totalM = 0; layers.forEach(function (l) { totalM += l[1]; });
    var fill = hw.fill == null ? 0.06 : hw.fill, df = [], ii = 0, lat = 0, fits = totalW <= hw.sramMB, off = 0;
    layers.forEach(function (l) {
      var units = Math.max(1, Math.floor(macsEff * l[1] / Math.max(totalM, 1)));
      var t = l[1] * 1e6 / units / cyc; df.push({ name: l[0], t: t, units: units, start: off }); ii = Math.max(ii, t); off += fill * t;
    });
    lat = off + ii;
    var dramDf = fits ? 0 : (totalW - hw.sramMB) * 1e6;
    return {
      npu: { layers: npu, latency: tNpu, throughput: 1 / tNpu, dram: dramNpu, resident: resident },
      df: { layers: df, latency: lat, ii: ii, throughput: 1 / ii, dram: dramDf, fits: fits, macsEff: macsEff },
      weightsMB: totalW
    };
  }

  // ------------------------------------------------------------- roofline
  var GPUS = {
    h100: { label: 'H100 SXM', bw: 3.35e12, flops: { bf16: 989e12, fp8: 1979e12 } },
    b200: { label: 'B200', bw: 8e12, flops: { bf16: 2250e12, fp8: 4500e12, fp4: 9000e12 } },
    rtx4090: { label: 'RTX 4090', bw: 1.008e12, flops: { bf16: 165e12, fp8: 330e12 } }
  };
  /** Decode step: time = max(weightBytes / BW, 2·P·batch / FLOPs). Returns tokens/s (all sequences) and the bound. KV traffic ignored. */
  function decode(paramsB, wbits, batch, gpu, math) {
    var g = GPUS[gpu], P = paramsB * 1e9, f = g.flops[math] || g.flops.bf16;
    var tm = P * wbits / 8 / g.bw, tc = 2 * P * batch / f, t = Math.max(tm, tc);
    return { tps: batch / t, perSeq: 1 / t, bound: tm >= tc ? 'memory' : 'compute', knee: f * wbits / 8 / (2 * g.bw), tm: tm, tc: tc };
  }

  var Pure = { rng: rng, randn: randn, sample: sample, qSym: qSym, qAsym: qAsym, mseSym: mseSym, sqnrDb: sqnrDb, absmax: absmax, percentile: percentile,
    aciqLaplaceMSE: aciqLaplaceMSE, aciqGaussMSE: aciqGaussMSE, aciqRatio: aciqRatio, klThreshold: klThreshold, calibrate: calibrate,
    minifloat: minifloat, positValues: positValues, formatValues: formatValues, formatStats: formatStats, roundTo: roundTo,
    effBits: effBits, BPW_PRESETS: BPW_PRESETS, modelBytes: modelBytes, makeW: makeW, quantGran: quantGran,
    packLayout: packLayout, bitSerialPasses: bitSerialPasses, cholesky: cholesky, invSPD: invSPD, makeLayer: makeLayer, outErr: outErr, rtn: rtn, gptq: gptq,
    fwht: fwht, kurtosis: kurtosis, quantVec: quantVec, softmax: softmax, kl: kl, entropy: entropy,
    makeMag: makeMag, sparsityMask: sparsityMask, NETS: NETS, schedule: schedule, GPUS: GPUS, decode: decode };
  if (typeof module !== 'undefined' && module.exports) { module.exports = Pure; return; }
  root.MOPure = Pure;

  // ============================================================ UI kit ==
  var doc = root.document;
  function el(tag, cls, html) { var e = doc.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  function fmt(x, d) { if (!isFinite(x)) return '∞'; var a = Math.abs(x); if (a >= 1e4 || (a > 0 && a < 1e-3)) return x.toExponential(d == null ? 2 : d).replace('e+', 'e'); return x.toFixed(d == null ? 2 : d); }
  function shell(host, title, kind, wide) {
    host.innerHTML = ''; host.id = host.id || ('lab-' + host.getAttribute('data-lab'));
    if (wide) host.classList.add('lab-wide');
    var head = el('div', 'lab-head', '<span class="lab-k">lab</span><span class="lab-t"></span>');
    head.querySelector('.lab-t').textContent = title;
    var rb = el('button', 'lab-reset', 'reset'); rb.type = 'button'; head.appendChild(rb);
    var body = el('div', 'lab-body'), ctl = el('div', 'lab-ctl'), view = el('div', 'lab-view');
    body.appendChild(ctl); body.appendChild(view); host.appendChild(head); host.appendChild(body);
    return { ctl: ctl, view: view, reset: rb };
  }
  function slider(ctl, o, cb) {
    var w = el('label', 'ctl'), top = el('span'), name = el('span'), out = el('output'), inp = el('input');
    name.textContent = o.label; top.appendChild(name); top.appendChild(out); w.appendChild(top);
    inp.type = 'range'; inp.min = o.min; inp.max = o.max; inp.step = o.step || 1; inp.value = o.value; w.appendChild(inp);
    var f = o.fmt || function (v) { return v; };
    function upd() { out.textContent = f(+inp.value); }
    inp.addEventListener('input', function () { upd(); cb(+inp.value); }); upd(); ctl.appendChild(w);
    return { get: function () { return +inp.value; }, set: function (v) { inp.value = v; upd(); } };
  }
  function select(ctl, o, cb) {
    var w = el('label', 'ctl'), top = el('span'), s = el('select'); top.textContent = o.label; w.appendChild(top);
    o.options.forEach(function (p) { var op = el('option'); op.value = p[0]; op.textContent = p[1]; s.appendChild(op); });
    s.value = o.value; s.addEventListener('change', function () { cb(s.value); }); w.appendChild(s); ctl.appendChild(w);
    return { get: function () { return s.value; }, set: function (v) { s.value = v; } };
  }
  function check(ctl, o, cb) {
    var w = el('label', 'ctl check'), i = el('input'); i.type = 'checkbox'; i.checked = !!o.value; w.appendChild(i);
    var t = el('span'); t.textContent = o.label; w.appendChild(t);
    i.addEventListener('change', function () { cb(i.checked); }); ctl.appendChild(w);
    return { get: function () { return i.checked; }, set: function (v) { i.checked = v; } };
  }
  function readouts(view, keys) {
    var box = el('div', 'readouts'), map = {};
    keys.forEach(function (k) { var d = el('div', '', '<b>–</b><span></span>'); d.querySelector('span').textContent = k[1]; box.appendChild(d); map[k[0]] = d; });
    view.appendChild(box);
    return function (k, v, cls) { var d = map[k]; if (!d) return; d.querySelector('b').textContent = v; d.className = cls || ''; };
  }
  function note(view, html) { var p = el('p', 'lab-note', html); view.appendChild(p); return p; }
  function svgBox(view, w, h) { var d = el('div', 'lab-svg'); view.appendChild(d); return { el: d, w: w, h: h, draw: function (inner) { d.innerHTML = '<svg viewBox="0 0 ' + w + ' ' + h + '" role="img">' + inner + '</svg>'; } }; }
  function esc(s) { return String(s).replace(/[&<>]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]; }); }
  function T(x, y, s, o) { o = o || {}; return '<text x="' + x + '" y="' + y + '" class="chart-lab"' + (o.anchor ? ' text-anchor="' + o.anchor + '"' : '') + ' style="' + (o.fill ? 'fill:' + o.fill + ';' : '') + (o.size ? 'font-size:' + o.size + 'px;' : '') + '">' + esc(s) + '</text>'; }
  function R(x, y, w, h, fill, o) { o = o || {}; return '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + Math.max(0, w).toFixed(1) + '" height="' + Math.max(0, h).toFixed(1) + '" rx="' + (o.rx || 0) + '" style="fill:' + fill + ';' + (o.op != null ? 'opacity:' + o.op + ';' : '') + (o.stroke ? 'stroke:' + o.stroke + ';stroke-width:1;' : '') + '"/>'; }
  function L(x1, y1, x2, y2, col, o) { o = o || {}; return '<line x1="' + x1.toFixed(1) + '" y1="' + y1.toFixed(1) + '" x2="' + x2.toFixed(1) + '" y2="' + y2.toFixed(1) + '" style="stroke:' + col + ';stroke-width:' + (o.w || 1) + ';' + (o.dash ? 'stroke-dasharray:' + o.dash + ';' : '') + '"/>'; }
  function P(d, col, o) { o = o || {}; return '<path d="' + d + '" style="fill:' + (o.fill || 'none') + ';stroke:' + col + ';stroke-width:' + (o.w || 1.5) + ';' + (o.op != null ? 'opacity:' + o.op + ';' : '') + 'stroke-linejoin:round;"/>'; }
  root.MOKit = { el: el, fmt: fmt, shell: shell, slider: slider, select: select, check: check, readouts: readouts, note: note, svgBox: svgBox, T: T, R: R, L: L, P: P, esc: esc };

  var LABS = {};

  // ----------------------------------------------------------- roofline
  LABS.roofline = function (host) {
    var ui = shell(host, 'Decode roofline: tokens/s vs batch', 'Systems'), st = { p: 70, gpu: 'h100', scheme: 'w4a16' };
    var SCH = { w16a16: [16, 'bf16', 'BF16 weights, BF16 math'], w8a8: [8, 'fp8', 'FP8 W8A8'], w4a16: [4.25, 'bf16', 'INT4 g128 weights (W4A16), BF16 math'], w4a8: [4.25, 'fp8', 'INT4 weights, FP8 math (W4A8)'], w4a4: [4.5, 'fp4', 'NVFP4 W4A4 (Blackwell only)'] };
    var sp = slider(ui.ctl, { label: 'parameters (B)', min: 1, max: 405, value: st.p, fmt: function (v) { return v + ' B'; } }, function (v) { st.p = v; draw(); });
    var sg = select(ui.ctl, { label: 'GPU', options: Object.keys(GPUS).map(function (k) { return [k, GPUS[k].label]; }), value: st.gpu }, function (v) { st.gpu = v; draw(); });
    var ss = select(ui.ctl, { label: 'scheme', options: Object.keys(SCH).map(function (k) { return [k, SCH[k][2]]; }), value: st.scheme }, function (v) { st.scheme = v; draw(); });
    var ro = readouts(ui.view, [['b1', 'tokens/s at batch 1'], ['knee', 'batch where compute takes over'], ['mem', 'weight memory']]);
    var box = svgBox(ui.view, 560, 230), nt = note(ui.view, '');
    function draw() {
      var s = SCH[st.scheme], g = GPUS[st.gpu], math = s[1], ok = !!g.flops[math];
      if (!ok) math = 'bf16';
      var d1 = decode(st.p, s[0], 1, st.gpu, math);
      ro('b1', fmt(d1.perSeq, 1)); ro('knee', '≈' + Math.round(d1.knee)); ro('mem', fmt(st.p * s[0] / 8, 1) + ' GB', st.p * s[0] / 8 > 80 ? 'bad' : '');
      var W = 560, H = 230, x0 = 48, y0 = 14, pw = W - x0 - 14, ph = H - y0 - 30, bs = [], i;
      for (i = 0; i <= 40; i++) bs.push(Math.pow(2, i * 10 / 40));
      var curves = [], ymax = 0;
      Object.keys(SCH).forEach(function (k) {
        var m = SCH[k][1]; if (!g.flops[m]) return;
        var pts = bs.map(function (b) { return decode(st.p, SCH[k][0], b, st.gpu, m).tps; }); curves.push([k, pts]); pts.forEach(function (v) { ymax = Math.max(ymax, v); });
      });
      var ly = function (v) { return y0 + ph - ph * Math.log10(Math.max(v, 1)) / Math.log10(ymax * 1.2); };
      var lx = function (b) { return x0 + pw * Math.log2(b) / 10; };
      var out = L(x0, y0, x0, y0 + ph, 'var(--rule-2)') + L(x0, y0 + ph, x0 + pw, y0 + ph, 'var(--rule-2)');
      [1, 4, 16, 64, 256, 1024].forEach(function (b) { out += T(lx(b), H - 12, String(b), { anchor: 'middle' }) + L(lx(b), y0, lx(b), y0 + ph, 'var(--rule)', { dash: '2 3' }); });
      [10, 100, 1e3, 1e4, 1e5, 1e6].forEach(function (v) { if (v < ymax * 1.2) out += T(x0 - 6, ly(v) + 3, v >= 1e3 ? (v / 1e3) + 'k' : String(v), { anchor: 'end' }); });
      out += T(x0 + pw, H - 1, 'batch (sequences decoded together) →', { anchor: 'end' }) + T(x0 + 4, y0 + 8, 'tokens/s, all sequences (log)');
      var cols = { w16a16: 'var(--ink-3)', w8a8: 'var(--c1)', w4a16: 'var(--acc)', w4a8: 'var(--c2)', w4a4: 'var(--c6)' };
      curves.forEach(function (c) {
        var d = c[1].map(function (v, j) { return (j ? 'L' : 'M') + lx(bs[j]).toFixed(1) + ',' + ly(v).toFixed(1); }).join('');
        out += P(d, cols[c[0]], { w: c[0] === st.scheme ? 2.6 : 1.2, op: c[0] === st.scheme ? 1 : 0.55 });
        var lv = c[1][c[1].length - 1]; out += T(x0 + pw - 2, ly(lv) - 4, SCH[c[0]][2].split(',')[0].replace(' weights', ''), { anchor: 'end', fill: cols[c[0]] });
      });
      box.draw(out);
      nt.innerHTML = (ok ? '' : '<b>' + g.label + ' has no FP4 matrix unit</b> — the curve falls back to BF16 math. ') + 'At batch 1 every scheme is <b>memory-bound</b>: time per token ≈ weight bytes ÷ ' + fmt(g.bw / 1e12, 2) + ' TB/s, so tokens/s scale with 16 ÷ bits. Past the knee (≈ FLOP/s × bytes-per-weight ÷ 2·BW) the step is <b>compute-bound</b> and only a faster math format (FP8, FP4) helps. KV-cache traffic, ignored here, moves the knee right for long contexts.';
    }
    ui.reset.addEventListener('click', function () { st = { p: 70, gpu: 'h100', scheme: 'w4a16' }; sp.set(70); sg.set('h100'); ss.set('w4a16'); draw(); });
    draw();
  };

  // ------------------------------------------------------------ formats
  LABS.formats = function (host) {
    var ui = shell(host, 'Every representable value, on one line', 'Formats'), st = { a: 'fp4', b: 'nf4', log: false };
    var F = [['int4', 'INT4 (two’s complement)'], ['fp4', 'FP4 E2M1'], ['nf4', 'NF4 (normal-float)'], ['fp6e2m3', 'FP6 E2M3'], ['fp6e3m2', 'FP6 E3M2'], ['e4m3', 'FP8 E4M3'], ['e5m2', 'FP8 E5M2'], ['posit8', 'posit⟨8,0⟩'], ['posit8e1', 'posit⟨8,1⟩'], ['log4', '4-bit log (power-of-two)'], ['int8', 'INT8']];
    var sa = select(ui.ctl, { label: 'format A', options: F, value: st.a }, function (v) { st.a = v; draw(); });
    var sb = select(ui.ctl, { label: 'format B', options: F, value: st.b }, function (v) { st.b = v; draw(); });
    var cl = check(ui.ctl, { label: 'log axis (|x|)', value: st.log }, function (v) { st.log = v; draw(); });
    var ro = readouts(ui.view, [['ca', 'A: distinct values'], ['ra', 'A: max · min>0'], ['cb', 'B: distinct values'], ['rb', 'B: max · min>0']]);
    var box = svgBox(ui.view, 560, 170), nt = note(ui.view, '');
    function draw() {
      var A = formatValues(st.a), B = formatValues(st.b), sA = formatStats(A), sB = formatStats(B);
      ro('ca', String(A.length)); ro('ra', fmt(sA.max, sA.max < 10 ? 3 : 0) + ' · ' + fmt(sA.minPos, 4)); ro('cb', String(B.length)); ro('rb', fmt(sB.max, sB.max < 10 ? 3 : 0) + ' · ' + fmt(sB.minPos, 4));
      var W = 560, x0 = 20, pw = W - 40, out = '';
      function row(vals, y, col, label) {
        var mx = Math.max.apply(null, vals.map(Math.abs)), s = '';
        s += T(x0, y - 22, label, { fill: col });
        s += L(x0, y, x0 + pw, y, 'var(--rule-2)');
        vals.forEach(function (v) {
          var x;
          if (st.log) { if (v <= 0) return; var lo = Math.log2(Math.min.apply(null, vals.filter(function (u) { return u > 0; }))), hi = Math.log2(mx); x = x0 + pw * (Math.log2(v) - lo) / Math.max(hi - lo, 1e-9); }
          else x = x0 + pw * (v + mx) / (2 * mx);
          s += L(x, y - 9, x, y + 9, col, { w: 1.4 });
        });
        if (!st.log) s += T(x0, y + 22, '−' + fmt(mx, mx < 10 ? 2 : 0)) + T(x0 + pw / 2, y + 22, '0', { anchor: 'middle' }) + T(x0 + pw, y + 22, fmt(mx, mx < 10 ? 2 : 0), { anchor: 'end' });
        else s += T(x0, y + 22, 'min>0') + T(x0 + pw, y + 22, 'max (each axis scaled to its own range)', { anchor: 'end' });
        return s;
      }
      out += row(A, 50, 'var(--acc)', F.filter(function (f) { return f[0] === st.a; })[0][1]);
      out += row(B, 130, 'var(--c1)', F.filter(function (f) { return f[0] === st.b; })[0][1]);
      box.draw(out);
      nt.innerHTML = 'Integers space their levels evenly; minifloats double the spacing every binade, so relative error is roughly constant (≈ 2<sup>−m−1</sup>); NF4 puts levels at Gaussian quantiles; posits taper — densest near ±1. A 4-bit format has at most 16 codes: E2M1 spends them on ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}. Each axis is scaled to its own maximum, so compare <b>shapes</b>, not positions.';
    }
    ui.reset.addEventListener('click', function () { st = { a: 'fp4', b: 'nf4', log: false }; sa.set('fp4'); sb.set('nf4'); cl.set(false); draw(); });
    draw();
  };

  // --------------------------------------------------------- granularity
  LABS.gran = function (host) {
    var ui = shell(host, 'Granularity vs error on a 64×512 weight matrix', 'Quantization'), st = { bits: 4, spread: 1.5, g: 64, out: true };
    var sb = slider(ui.ctl, { label: 'bits', min: 2, max: 8, value: st.bits }, function (v) { st.bits = v; draw(); });
    var ss = slider(ui.ctl, { label: 'row-scale spread (decades)', min: 0, max: 3, step: 0.25, value: st.spread }, function (v) { st.spread = v; draw(); });
    var sg = select(ui.ctl, { label: 'group size', options: [[16, '16'], [32, '32'], [64, '64'], [128, '128'], [256, '256']], value: st.g }, function (v) { st.g = +v; draw(); });
    var so = check(ui.ctl, { label: 'outlier input columns (×6)', value: st.out }, function (v) { st.out = v; draw(); });
    var box = svgBox(ui.view, 560, 150), nt = note(ui.view, '');
    function draw() {
      var W = makeW(64, 512, st.spread, 5, st.out), res = ['tensor', 'channel', 'group'].map(function (g) { return [g, quantGran(W, st.bits, g, st.g, 16)]; });
      var mx = Math.max.apply(null, res.map(function (r) { return r[1].sqnr; })) * 1.15 + 1, out = '', y = 18;
      res.forEach(function (r, i) {
        var w = 380 * Math.max(0, r[1].sqnr) / mx, lab = r[0] === 'group' ? 'per-group (g=' + st.g + ')' : 'per-' + r[0];
        out += T(0, y + i * 42 + 14, lab) + R(120, y + i * 42, w, 22, ['var(--ink-3)', 'var(--c1)', 'var(--acc)'][i], { rx: 3 });
        out += T(126 + w, y + i * 42 + 15, fmt(r[1].sqnr, 1) + ' dB SQNR · ' + fmt(r[1].bpw, 3) + ' bits/weight');
      });
      box.draw(out);
      nt.innerHTML = 'Each extra 6.02 dB of SQNR is worth one more bit. Per-channel fixes rows whose scales differ; it cannot fix <b>columns</b> (input channels) that are loud in every row — that needs groups along the input dimension, or the transforms of Chapter 8. Group scales are not free: a 16-bit scale per ' + st.g + ' weights costs ' + fmt(16 / st.g, 3) + ' bits per weight.';
    }
    ui.reset.addEventListener('click', function () { st = { bits: 4, spread: 1.5, g: 64, out: true }; sb.set(4); ss.set(1.5); sg.set(64); so.set(true); draw(); });
    draw();
  };

  // ----------------------------------------------------------------- bpw
  LABS.bpw = function (host) {
    var ui = shell(host, 'Effective bits per weight and model memory', 'Quantization'), st = { p: 70, a: 'int4g128', b: 'nvfp4' };
    var opts = Object.keys(BPW_PRESETS).map(function (k) { return [k, BPW_PRESETS[k].label]; });
    var sp = slider(ui.ctl, { label: 'parameters (B)', min: 1, max: 1000, value: st.p, fmt: function (v) { return v + ' B'; } }, function (v) { st.p = v; draw(); });
    var sa = select(ui.ctl, { label: 'format A', options: opts, value: st.a }, function (v) { st.a = v; draw(); });
    var sb = select(ui.ctl, { label: 'format B', options: opts, value: st.b }, function (v) { st.b = v; draw(); });
    var ro = readouts(ui.view, [['ba', 'A: bits / weight'], ['ma', 'A: weights'], ['bb', 'B: bits / weight'], ['mb', 'B: weights']]);
    var box = svgBox(ui.view, 560, 120), nt = note(ui.view, '');
    function draw() {
      var A = BPW_PRESETS[st.a], B = BPW_PRESETS[st.b], ea = effBits(A), eb = effBits(B);
      ro('ba', fmt(ea, 3)); ro('ma', fmt(modelBytes(st.p * 1e9, ea) / 1e9, 1) + ' GB'); ro('bb', fmt(eb, 3)); ro('mb', fmt(modelBytes(st.p * 1e9, eb) / 1e9, 1) + ' GB');
      var out = '';
      [[A, ea, 'var(--acc)', 8], [B, eb, 'var(--c1)', 62]].forEach(function (r) {
        var x = 0, sc = 30;
        out += R(x, r[3], r[0].elem * sc, 26, r[2], { rx: 2, op: 0.85 }) + T(x + 4, r[3] + 17, 'element ' + fmt(r[0].elem, 2) + ' b', { fill: 'var(--bg)' });
        x += r[0].elem * sc;
        var meta = r[1] - r[0].elem;
        if (meta > 0) out += R(x, r[3], meta * sc, 26, 'var(--c4)', { rx: 2 }) + T(x + meta * sc + 4, r[3] + 17, '+' + fmt(meta, 3) + ' b scales/zeros');
      });
      box.draw(out);
      nt.innerHTML = 'Scales are metadata every kernel must read. NVFP4 spends 8 bits per 16 values (0.5 b/w) to get a finer, FP8-valued scale; MXFP4 spends 8 bits per 32 (0.25 b/w) on a power-of-two scale; INT4 g128 with a 16-bit scale and a 4-bit zero spends ≈0.16 b/w. Weights only — add the KV cache and activations for a serving budget.';
    }
    ui.reset.addEventListener('click', function () { st = { p: 70, a: 'int4g128', b: 'nvfp4' }; sp.set(70); sa.set('int4g128'); sb.set('nvfp4'); draw(); });
    draw();
  };

  // --------------------------------------------------------------- calib
  LABS.calib = function (host) {
    var ui = shell(host, 'Calibration bench: where should the clip go?', 'Calibration'), st = { dist: 'outlier', bits: 4, method: 'mse', frac: 0.2 };
    var sd = select(ui.ctl, { label: 'tensor', options: [['gauss', 'Gaussian (weights)'], ['laplace', 'Laplace (activations)'], ['outlier', 'Gaussian + rare outliers'], ['relu', 'post-ReLU (half-normal)']], value: st.dist }, function (v) { st.dist = v; draw(); });
    var sb = slider(ui.ctl, { label: 'bits', min: 2, max: 8, value: st.bits }, function (v) { st.bits = v; draw(); });
    var sf = slider(ui.ctl, { label: 'outlier fraction (‰)', min: 0, max: 5, step: 0.1, value: st.frac }, function (v) { st.frac = v; draw(); });
    var sm = select(ui.ctl, { label: 'highlight', options: [['minmax', 'min–max'], ['pct', 'percentile 99.99'], ['mse', 'MSE search'], ['kl', 'KL (entropy)'], ['aciq', 'ACIQ (Laplace)']], value: st.method }, function (v) { st.method = v; draw(); });
    var box = svgBox(ui.view, 560, 200), tbl = el('div', 'table-wrap'); ui.view.appendChild(tbl); var nt = note(ui.view, '');
    function draw() {
      var xs = sample(st.dist, 20000, 9, st.frac / 1000), mx = absmax(xs), M = ['minmax', 'pct', 'mse', 'kl', 'aciq'], N = { minmax: 'min–max', pct: 'percentile 99.99', mse: 'MSE search', kl: 'KL (entropy)', aciq: 'ACIQ (Laplace)' };
      var res = M.map(function (m) { var c = calibrate(xs, m, st.bits); var q = Array.prototype.map.call(xs, function (x) { return qSym(x, c, st.bits); }); return [m, c, sqnrDb(xs, q)]; });
      var best = res.reduce(function (a, b) { return b[2] > a[2] ? b : a; });
      // histogram (log counts) over the central range
      var W = 560, H = 200, x0 = 10, pw = W - 20, ph = 150, nb = 120, lo = st.dist === 'relu' ? 0 : -mx, hi = mx, hist = new Float64Array(nb), i;
      for (i = 0; i < xs.length; i++) { var k = Math.min(nb - 1, Math.floor((xs[i] - lo) / (hi - lo) * nb)); hist[k]++; }
      var hm = Math.log10(Math.max.apply(null, hist) + 1), out = '';
      for (i = 0; i < nb; i++) { var hh = ph * Math.log10(hist[i] + 1) / hm; out += R(x0 + i * pw / nb, 10 + ph - hh, pw / nb - 0.6, hh, 'var(--ink-4)', { op: 0.7 }); }
      var X = function (v) { return x0 + pw * (v - lo) / (hi - lo); };
      var sel = res.filter(function (r) { return r[0] === st.method; })[0], c = sel[1], qmax = Math.pow(2, st.bits - 1) - 1;
      if (st.bits <= 5) for (var q = -qmax; q <= qmax; q++) { var xv = q * c / qmax; if (xv >= lo) out += L(X(xv), 10 + ph, X(xv), 10 + ph + 7, 'var(--acc)', { w: 1 }); }
      out += L(X(c), 6, X(c), 10 + ph, 'var(--acc)', { w: 2 }); if (lo < 0) out += L(X(-c), 6, X(-c), 10 + ph, 'var(--acc)', { w: 2 });
      out += T(X(c) + 4, 18, '±' + fmt(c, 2) + ' (' + N[st.method] + ')', { fill: 'var(--acc)' });
      out += T(x0, H - 8, fmt(lo, 1)) + T(x0 + pw, H - 8, fmt(hi, 1) + ' = max|x|', { anchor: 'end' }) + T(x0 + pw / 2, H - 8, 'histogram, log counts · ticks = quantization levels', { anchor: 'middle' });
      box.draw(out);
      tbl.innerHTML = '<table><thead><tr><th>method</th><th>clip c</th><th>c / max|x|</th><th>SQNR</th></tr></thead><tbody>' + res.map(function (r) { return '<tr><td>' + N[r[0]] + (r === best ? ' ★' : '') + '</td><td>' + fmt(r[1], 3) + '</td><td>' + fmt(r[1] / mx, 3) + '</td><td>' + fmt(r[2], 2) + ' dB</td></tr>'; }).join('') + '</tbody></table>';
      nt.innerHTML = 'At 8 bits every method is within a fraction of a dB — the grid is fine enough that clipping barely matters. At 4 bits min–max wastes most levels on a tail that holds 0.0' + Math.round(st.frac * 10) + ' % of the values. MSE search is the ground truth for this metric; KL optimises a different objective (distribution shape), and ACIQ is a closed-form guess from one statistic.';
    }
    ui.reset.addEventListener('click', function () { st = { dist: 'outlier', bits: 4, method: 'mse', frac: 0.2 }; sd.set('outlier'); sb.set(4); sf.set(0.2); sm.set('mse'); draw(); });
    draw();
  };

  // ---------------------------------------------------------------- pack
  LABS.pack = function (host) {
    var ui = shell(host, 'Packing b-bit values into machine words', 'Bit-width'), st = { bits: 3, word: 32, mode: 'dense' };
    var sb = slider(ui.ctl, { label: 'value width (bits)', min: 1, max: 8, value: st.bits }, function (v) { st.bits = v; draw(); });
    var sw = select(ui.ctl, { label: 'word', options: [[8, '8-bit byte'], [32, '32-bit word']], value: st.word }, function (v) { st.word = +v; draw(); });
    var sm = select(ui.ctl, { label: 'layout', options: [['dense', 'dense (values straddle words)'], ['aligned', 'word-aligned (no straddling)'], ['planes', 'bit-planes']], value: st.mode }, function (v) { st.mode = v; draw(); });
    var ro = readouts(ui.view, [['eff', 'storage efficiency'], ['per', 'values per word'], ['st', 'values straddling'], ['ops', 'ALU ops / value to unpack']]);
    var box = svgBox(ui.view, 560, 120), nt = note(ui.view, '');
    function draw() {
      var r = packLayout(st.bits, st.word, st.mode, 4096);
      ro('eff', fmt(100 * r.efficiency, 1) + ' %', r.efficiency < 0.95 ? 'bad' : 'good'); ro('per', st.mode === 'planes' ? '1 bit × ' + st.word : fmt(r.perWord, 2)); ro('st', fmt(100 * r.straddle, 1) + ' %'); ro('ops', fmt(r.opsPerValue, 1));
      var cell = 520 / (st.word * 2), out = '', cols = ['var(--acc)', 'var(--c1)', 'var(--c2)', 'var(--c4)', 'var(--c6)', 'var(--c5)', 'var(--c3)'];
      for (var w = 0; w < 2; w++) {
        out += T(0, 14 + w * 0, w === 0 ? 'word 0' : '', {});
        for (var b = 0; b < st.word; b++) {
          var gb = w * st.word + b, v, bitIn;
          if (st.mode === 'dense') { v = Math.floor(gb / st.bits); }
          else if (st.mode === 'aligned') { var per = Math.floor(st.word / st.bits); v = b < per * st.bits ? w * per + Math.floor(b / st.bits) : -1; }
          else { v = gb; bitIn = 0; }
          var x = 20 + gb * cell, fill = v < 0 ? 'var(--sunk)' : cols[(st.mode === 'planes' ? 0 : v) % cols.length];
          out += R(x, 24, cell - 1, 30, fill, { op: v < 0 ? 1 : 0.75 });
        }
        out += T(20 + w * st.word * cell, 70, 'word ' + w) ;
      }
      out += T(20, 95, st.mode === 'planes' ? 'plane 0 holds bit 0 of 32 consecutive values; plane k holds bit k — read only the planes you need' : 'each colour is one ' + st.bits + '-bit value; grey bits are wasted', {});
      box.draw(out);
      nt.innerHTML = 'Dense packing wastes nothing but makes some values straddle two words (extra shift, mask and OR to reassemble). Word-aligned packing is what most kernels ship for 3-, 5- and 6-bit types: simple, but ' + st.word + ' mod ' + st.bits + ' = ' + (st.word % st.bits) + ' bits per word are lost. Bit-planes cost <b>b</b> loads per value but let a bit-serial engine stop after the planes it needs (Matryoshka slicing, §5.6). Bit-serial dot products cost <b>w×a</b> AND-popcount passes: ' + st.bits + '×' + st.bits + ' = ' + bitSerialPasses(st.bits, st.bits) + '.';
    }
    ui.reset.addEventListener('click', function () { st = { bits: 3, word: 32, mode: 'dense' }; sb.set(3); sw.set(32); sm.set('dense'); draw(); });
    draw();
  };

  // ---------------------------------------------------------------- gptq
  LABS.gptq = function (host) {
    var ui = shell(host, 'RTN vs GPTQ on a 16×64 layer (256 calibration tokens)', 'PTQ'), st = { bits: 3, upto: 64, damp: 0.01 };
    var layer = makeLayer(16, 64, 256, 3);
    var sb = slider(ui.ctl, { label: 'bits', min: 2, max: 8, value: st.bits }, function (v) { st.bits = v; cache = {}; draw(); });
    var su = slider(ui.ctl, { label: 'columns processed', min: 0, max: 64, value: st.upto }, function (v) { st.upto = v; draw(); });
    var sd = select(ui.ctl, { label: 'dampening λ', options: [['0.001', '0.1 % of mean diag'], ['0.01', '1 % (default)'], ['0.1', '10 %']], value: '0.01' }, function (v) { st.damp = +v; cache = {}; draw(); });
    var ro = readouts(ui.view, [['rtn', 'RTN output error'], ['gq', 'GPTQ output error'], ['gain', 'GPTQ / RTN']]);
    var box = svgBox(ui.view, 560, 160), nt = note(ui.view, ''), cache = {};
    function curve() {
      var key = st.bits + '|' + st.damp; if (cache[key]) return cache[key];
      var Rq = rtn(layer.W, st.bits), r = outErr(layer.W, Rq, layer.X), pts = [];
      for (var u = 0; u <= 64; u += 4) pts.push([u, outErr(layer.W, gptq(layer.W, layer.X, st.bits, st.damp, u), layer.X)]);
      return (cache[key] = { r: r, pts: pts });
    }
    function draw() {
      var c = curve(), g = outErr(layer.W, gptq(layer.W, layer.X, st.bits, st.damp, st.upto), layer.X);
      ro('rtn', fmt(100 * c.r, 3) + ' %'); ro('gq', fmt(100 * g, 3) + ' %', g < c.r ? 'good' : ''); ro('gain', fmt(g / c.r, 2) + '×');
      var W = 560, H = 160, x0 = 44, pw = W - 60, ph = 120, ym = Math.max(c.r, c.pts[c.pts.length - 1][1]) * 1.25, out = '';
      var X = function (u) { return x0 + pw * u / 64; }, Y = function (v) { return 10 + ph - ph * v / ym; };
      out += L(x0, 10, x0, 10 + ph, 'var(--rule-2)') + L(x0, 10 + ph, x0 + pw, 10 + ph, 'var(--rule-2)');
      out += L(x0, Y(c.r), x0 + pw, Y(c.r), 'var(--ink-3)', { dash: '4 3' }) + T(x0 + pw, Y(c.r) - 4, 'RTN (all 64 columns)', { anchor: 'end' });
      out += P(c.pts.map(function (p, i) { return (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ',' + Y(p[1]).toFixed(1); }).join(''), 'var(--acc)', { w: 2 });
      out += L(X(st.upto), 10, X(st.upto), 10 + ph, 'var(--acc)', { dash: '2 2' });
      out += T(x0 - 6, 14, fmt(100 * ym, 2) + '%', { anchor: 'end' }) + T(x0 - 6, 10 + ph, '0', { anchor: 'end' }) + T(x0 + pw / 2, H - 4, 'columns quantized by GPTQ (the rest still FP, already error-compensated)', { anchor: 'middle' });
      box.draw(out);
      nt.innerHTML = 'Output error ‖(W−Q)X‖²/‖WX‖² on held-in calibration activations. Early on the GPTQ curve sits <i>below zero error growth</i> because untouched columns are FP; at the end all 64 columns are quantized and the error is ' + fmt(c.r / Math.max(g, 1e-12), 1) + '× lower than RTN with the <b>same scales and the same grid</b> — only the rounding decisions differ. Inputs here share eight latent factors (correlated features), which is what gives the inverse Hessian something to exploit.';
    }
    ui.reset.addEventListener('click', function () { st = { bits: 3, upto: 64, damp: 0.01 }; cache = {}; sb.set(3); su.set(64); sd.set('0.01'); draw(); });
    draw();
  };

  // --------------------------------------------------------------- rotate
  LABS.rotate = function (host) {
    var ui = shell(host, 'Walsh–Hadamard rotation vs outlier channels (one 256-dim token)', 'Outliers'), st = { k: 3, mag: 20, rot: true };
    var sk = slider(ui.ctl, { label: 'outlier channels', min: 0, max: 16, value: st.k }, function (v) { st.k = v; draw(); });
    var sm = slider(ui.ctl, { label: 'outlier magnitude (×σ)', min: 2, max: 60, value: st.mag }, function (v) { st.mag = v; draw(); });
    var sr = check(ui.ctl, { label: 'apply Hadamard rotation', value: st.rot }, function (v) { st.rot = v; draw(); });
    var ro = readouts(ui.view, [['kurt', 'kurtosis (Gaussian = 3)'], ['int4', 'INT4 per-token SQNR'], ['nv', 'NVFP4 SQNR'], ['mx', 'MXFP4 SQNR']]);
    var box = svgBox(ui.view, 560, 150), nt = note(ui.view, '');
    function draw() {
      var r = rng(21), v = new Float64Array(256), i;
      for (i = 0; i < 256; i++) v[i] = randn(r);
      for (i = 0; i < st.k; i++) v[(i * 37 + 11) % 256] = st.mag * (i % 2 ? -1 : 1);
      var x = st.rot ? fwht(v) : v;
      var s = function (sch) { var q = quantVec(x, sch); if (st.rot) { q = fwht(q); } return sqnrDb(v, q); };
      ro('kurt', fmt(kurtosis(x), 1), kurtosis(x) > 6 ? 'bad' : 'good'); ro('int4', fmt(s('int4'), 1) + ' dB'); ro('nv', fmt(s('nvfp4'), 1) + ' dB'); ro('mx', fmt(s('mxfp4'), 1) + ' dB');
      var mx = absmax(x), out = '', bw = 540 / 256;
      for (i = 0; i < 256; i++) { var h = 60 * x[i] / mx; out += R(10 + i * bw, h > 0 ? 70 - h : 70, bw * 0.8, Math.abs(h), Math.abs(v[i]) > 6 && !st.rot ? 'var(--c5)' : 'var(--acc)', { op: 0.8 }); }
      out += L(10, 70, 550, 70, 'var(--rule-2)') + T(10, 146, st.rot ? 'channels after H (energy of each outlier spread over all 256)' : 'channels before rotation', {}) + T(550, 146, 'max |x| = ' + fmt(mx, 1), { anchor: 'end' });
      box.draw(out);
      nt.innerHTML = 'Rotation is orthogonal — H<sup>T</sup>H = I — so it changes nothing mathematically and can be folded into adjacent weights. What it changes is the <b>shape</b>: kurtosis falls toward 3 and absmax per-token INT4 recovers. Block-scaled FP4 already isolates outliers to their 16- or 32-element block, so it gains less from rotation — the 2025–26 finding that rotations matter less for NVFP4 than for INT4.';
    }
    ui.reset.addEventListener('click', function () { st = { k: 3, mag: 20, rot: true }; sk.set(3); sm.set(20); sr.set(true); draw(); });
    draw();
  };

  // ------------------------------------------------------------------ kd
  LABS.kd = function (host) {
    var ui = shell(host, 'Temperature and the dark knowledge in a teacher’s logits', 'Distillation'), st = { T: 4 };
    var labels = ['tabby', 'tiger cat', 'lynx', 'Egyptian cat', 'fox', 'dog', 'teapot', 'car', 'banana', 'cloud'];
    var zt = [9.0, 7.6, 6.1, 7.1, 3.0, 2.2, -1.0, -2.0, -1.5, -2.5], zs = [8.0, 4.0, 5.5, 3.0, 4.5, 3.5, 0.5, -1.0, -0.5, -1.0];
    var sT = slider(ui.ctl, { label: 'temperature T', min: 0.5, max: 10, step: 0.5, value: st.T }, function (v) { st.T = v; draw(); });
    var ro = readouts(ui.view, [['top', 'teacher p(top) at T'], ['dark', 'mass on other classes'], ['fkl', 'KL(teacher‖student) · T²'], ['rkl', 'KL(student‖teacher) · T²']]);
    var box = svgBox(ui.view, 560, 210), nt = note(ui.view, '');
    function draw() {
      var p = softmax(zt, st.T), q = softmax(zs, st.T), out = '', bw = 48;
      ro('top', fmt(p[0], 3)); ro('dark', fmt(1 - p[0], 3)); ro('fkl', fmt(kl(p, q) * st.T * st.T, 3)); ro('rkl', fmt(kl(q, p) * st.T * st.T, 3));
      for (var i = 0; i < 10; i++) {
        var x = 20 + i * 53, ht = 140 * p[i], hs = 140 * q[i];
        out += R(x, 150 - ht, bw / 2 - 2, ht, 'var(--acc)', { rx: 2 }) + R(x + bw / 2, 150 - hs, bw / 2 - 2, hs, 'var(--c1)', { rx: 2, op: 0.7 });
        out += '<text x="' + (x + bw / 2) + '" y="166" class="chart-lab" text-anchor="end" transform="rotate(-35 ' + (x + bw / 2) + ' 166)">' + esc(labels[i]) + '</text>';
      }
      out += R(380, 4, 10, 10, 'var(--acc)') + T(394, 13, 'teacher') + R(450, 4, 10, 10, 'var(--c1)', { op: 0.7 }) + T(464, 13, 'student');
      box.draw(out);
      nt.innerHTML = 'At T = 1 the teacher says “tabby” with p = ' + fmt(softmax(zt, 1)[0], 2) + ' and almost nothing else. Raising T reveals that <i>tiger cat</i> and <i>Egyptian cat</i> are close and <i>teapot</i> is not — similarity structure a one-hot label never carries. Gradients of the softened KL shrink as 1/T², hence the T² factor. Forward KL (teacher‖student) is mode-covering; reverse KL is mode-seeking — the choice behind MiniLLM and on-policy distillation.';
    }
    ui.reset.addEventListener('click', function () { st.T = 4; sT.set(4); draw(); });
    draw();
  };

  // ------------------------------------------------------------------ nm
  LABS.nm = function (host) {
    var ui = shell(host, 'Five sparsity patterns on the same 16×16 weights', 'Sparsity'), st = { pat: 'nm24', s: 0.5 };
    var Wm = makeMag(16, 11);
    var sp = select(ui.ctl, { label: 'pattern', options: [['unstructured', 'unstructured (magnitude)'], ['nm24', '2:4 semi-structured'], ['nm48', '4:8 semi-structured'], ['nm14', '1:4 (75 %)'], ['block', 'block 4×4'], ['channel', 'output channels (rows)']], value: st.pat }, function (v) { st.pat = v; draw(); });
    var ss = slider(ui.ctl, { label: 'target sparsity (free patterns)', min: 0.1, max: 0.9, step: 0.05, value: st.s, fmt: function (v) { return Math.round(v * 100) + ' %'; } }, function (v) { st.s = v; draw(); });
    var ro = readouts(ui.view, [['sp', 'sparsity'], ['en', 'weight energy kept'], ['meta', 'index bits / kept weight'], ['hw', 'who can skip it']]);
    var box = svgBox(ui.view, 560, 230), nt = note(ui.view, '');
    function draw() {
      var o = st.pat === 'nm24' ? ['nm', { N: 2, M: 4 }] : st.pat === 'nm48' ? ['nm', { N: 4, M: 8 }] : st.pat === 'nm14' ? ['nm', { N: 1, M: 4 }] : st.pat === 'block' ? ['block', { b: 4, s: st.s }] : [st.pat, { s: st.s }];
      var r = sparsityMask(Wm, o[0], o[1]), mx = 0, out = '', i, j;
      Wm.forEach(function (row) { row.forEach(function (x) { mx = Math.max(mx, Math.abs(x)); }); });
      var HW = { unstructured: 'CPUs/sparse kernels at > 70–90 %', nm24: 'NVIDIA sparse tensor cores (2×)', nm48: 'some NPUs; not NVIDIA TCs', nm14: 'research HW (e.g. 1:4 engines)', block: 'block-sparse GPU/NPU kernels', channel: 'everyone — it is just a smaller dense matrix' };
      ro('sp', Math.round(100 * r.sparsity) + ' %'); ro('en', fmt(100 * r.energy, 1) + ' %'); ro('meta', st.pat === 'channel' ? '0' : fmt(r.metaBitsPerKept, 2)); ro('hw', HW[st.pat]);
      for (i = 0; i < 16; i++) for (j = 0; j < 16; j++) {
        var a = Math.abs(Wm[i][j]) / mx, keep = r.mask[i][j];
        out += R(10 + j * 13, 10 + i * 13, 12, 12, keep ? 'var(--acc)' : 'var(--ink-4)', { op: keep ? 0.25 + 0.75 * a : 0.12 + 0.2 * a, rx: 1.5 });
      }
      if (st.pat.indexOf('nm') === 0) { var M = st.pat === 'nm48' ? 8 : 4; for (j = M; j < 16; j += M) out += L(10 + j * 13 - 0.5, 8, 10 + j * 13 - 0.5, 220, 'var(--rule-2)'); }
      out += T(230, 24, 'colour = kept · brightness = |w|') + T(230, 44, 'grey = pruned');
      out += T(230, 80, 'Energy kept is what the model “feels”:') + T(230, 98, 'unstructured always keeps the most,') + T(230, 116, 'structure costs energy but buys speed.');
      box.draw(out);
      nt.innerHTML = 'Fixed ratios (2:4, 4:8, 1:4) ignore the sparsity slider: the pattern defines it. 2:4 stores a 2-bit position per kept weight; an unstructured bitmask costs 1 bit per <i>original</i> weight (2 per kept at 50 %). Only patterns the hardware understands turn into speed; the rest only save storage once compressed.';
    }
    ui.reset.addEventListener('click', function () { st = { pat: 'nm24', s: 0.5 }; sp.set('nm24'); ss.set(0.5); draw(); });
    draw();
  };

  // ------------------------------------------------------------ dataflow
  LABS.dataflow = function (host) {
    var ui = shell(host, 'Same network, two machines: NPU overlay vs spatial dataflow', 'Hardware', false);
    var st = { net: 'cnn', macs: 4096, sram: 16, bw: 25, wb: 8, ab: 8, lut: true };
    var sn = select(ui.ctl, { label: 'network', options: Object.keys(NETS).map(function (k) { return [k, NETS[k].label]; }), value: st.net }, function (v) { st.net = v; draw(); });
    var smc = select(ui.ctl, { label: 'MAC budget (8-bit MACs / cycle)', options: [[1024, '1 024'], [4096, '4 096'], [16384, '16 384']], value: st.macs }, function (v) { st.macs = +v; draw(); });
    var ssr = slider(ui.ctl, { label: 'on-chip SRAM (MB)', min: 2, max: 64, value: st.sram, fmt: function (v) { return v + ' MB'; } }, function (v) { st.sram = v; draw(); });
    var sbw = slider(ui.ctl, { label: 'DRAM bandwidth (GB/s)', min: 5, max: 200, step: 5, value: st.bw }, function (v) { st.bw = v; draw(); });
    var swb = slider(ui.ctl, { label: 'weight bits', min: 1, max: 8, value: st.wb }, function (v) { st.wb = v; draw(); });
    var sab = slider(ui.ctl, { label: 'activation bits', min: 1, max: 8, value: st.ab }, function (v) { st.ab = v; draw(); });
    var sl = check(ui.ctl, { label: 'LUT fabric: MACs scale as 64/(w·a)', value: st.lut }, function (v) { st.lut = v; draw(); });
    var ro = readouts(ui.view, [['nl', 'NPU latency / frame'], ['nt', 'NPU frames/s'], ['dl', 'dataflow latency'], ['dt', 'dataflow frames/s'], ['w', 'weights on chip?']]);
    var box = svgBox(ui.view, 560, 250), nt = note(ui.view, '');
    function draw() {
      var net = NETS[st.net], s = schedule(net.layers, { macs: st.macs, ghz: 1, sramMB: st.sram, bwGBs: st.bw, wbits: st.wb, abits: st.ab, lut: st.lut, fill: net.fill });
      ro('nl', fmt(s.npu.latency * 1e3, 2) + ' ms'); ro('nt', fmt(s.npu.throughput, 0));
      ro('dl', s.df.fits ? fmt(s.df.latency * 1e3, 2) + ' ms' : 'does not fit', s.df.fits ? '' : 'bad'); ro('dt', s.df.fits ? fmt(s.df.throughput, 0) : '—', s.df.fits && s.df.throughput > s.npu.throughput ? 'good' : '');
      ro('w', fmt(s.weightsMB, 1) + ' MB ' + (s.weightsMB <= st.sram ? '✓' : '✗'), s.weightsMB <= st.sram ? 'good' : 'bad');
      var frames = 3, out = '', span = Math.max(s.npu.latency * frames, s.df.fits ? s.df.latency + s.df.ii * (frames - 1) : 0), X = function (t) { return 70 + 480 * t / span; }, cols = ['var(--acc)', 'var(--c1)', 'var(--c2)', 'var(--c4)', 'var(--c6)', 'var(--c5)', 'var(--c3)', 'var(--ink-3)', 'var(--acc)'];
      out += T(0, 22, 'NPU') + T(0, 34, 'overlay');
      for (var f = 0; f < frames; f++) { var t = f * s.npu.latency; s.npu.layers.forEach(function (l, i) { out += R(X(t), 12, Math.max(0.6, X(t + l.t) - X(t)), 26, cols[i % cols.length], { op: l.bound === 'memory' ? 0.35 : 0.85 }); t += l.t; }); out += T(X(f * s.npu.latency) + 2, 50, 'frame ' + (f + 1)); }
      if (s.df.fits) {
        out += T(70, 58, 'dataflow stages');
        s.df.layers.forEach(function (l, i) {
          var y = 64 + i * 19, start = l.start;
          for (var f2 = 0; f2 < frames; f2++) out += R(X(start + f2 * s.df.ii), y, Math.max(0.6, X(l.t) - X(0)), 15, cols[i % cols.length], { op: 0.85, rx: 1 });
          out += T(66, y + 11, l.name, { anchor: 'end', size: 8 });
        });
      } else out += T(70, 100, 'Weights (' + fmt(s.weightsMB, 1) + ' MB) exceed on-chip SRAM: a pure dataflow mapping needs more chips or lower weight bits.', { fill: 'var(--c5)' });
      out += L(70, 244, 550, 244, 'var(--rule-2)') + T(550, 240, fmt(span * 1e3, 2) + ' ms', { anchor: 'end' });
      box.draw(out);
      nt.innerHTML = 'NPU: one array runs layer after layer; pale bars are memory-bound (weights streamed from DRAM because the model does not fit in SRAM). Dataflow: every layer gets its own slice of the fabric, sized by its work, so frames overlap and throughput = 1 ÷ slowest stage (II = ' + (s.df.fits ? fmt(s.df.ii * 1e6, 1) + ' µs' : '—') + '). On a LUT fabric, dropping from 8×8 to ' + st.wb + '×' + st.ab + ' bits multiplies the MACs you can afford by ' + fmt(64 / (st.wb * st.ab), 1) + '× — why dataflow designs chase arbitrary low bit-widths.';
    }
    ui.reset.addEventListener('click', function () { st = { net: 'cnn', macs: 4096, sram: 16, bw: 25, wb: 8, ab: 8, lut: true }; sn.set('cnn'); smc.set(4096); ssr.set(16); sbw.set(25); swb.set(8); sab.set(8); sl.set(true); draw(); });
    draw();
  };

  // ---------------------------------------------------------------- hero
  function hero() {
    var fig = doc.getElementById('hqFig'), rg = doc.getElementById('hqRange'); if (!fig || !rg) return;
    var N = 480, xs = new Float64Array(N); for (var i = 0; i < N; i++) { var t = i / (N - 1); xs[i] = 0.62 * Math.sin(2 * Math.PI * 1.3 * t) + 0.28 * Math.sin(2 * Math.PI * 4.1 * t + 1) + 0.08 * Math.sin(2 * Math.PI * 11 * t); }
    function draw() {
      var b = +rg.value, lv = Math.pow(2, b), W = 520, H = 220, out = '', q = new Float64Array(N), k;
      for (k = 0; k < N; k++) q[k] = qAsym(xs[k], -1, 1, b);
      var Y = function (v) { return H / 2 - v * (H / 2 - 12); }, X = function (j) { return 4 + (W - 8) * j / (N - 1); };
      if (b <= 5) for (var l = 0; l < lv; l++) { var yv = -1 + 2 * l / (lv - 1); out += L(4, Y(yv), W - 4, Y(yv), 'var(--rule)', { w: 1 }); }
      out += P(Array.prototype.map.call(xs, function (v, j) { return (j ? 'L' : 'M') + X(j).toFixed(1) + ',' + Y(v).toFixed(1); }).join(''), 'var(--ink-3)', { w: 1.5, op: 0.8 });
      var d = 'M' + X(0).toFixed(1) + ',' + Y(q[0]).toFixed(1); for (k = 1; k < N; k++) { d += 'H' + X(k).toFixed(1); if (q[k] !== q[k - 1]) d += 'V' + Y(q[k]).toFixed(1); }
      out += P(d, 'var(--acc)', { w: 2.2 });
      fig.innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="A smooth signal and its ' + b + '-bit quantization">' + out + '</svg>';
      doc.getElementById('hqVal').textContent = b; doc.getElementById('hqLv').textContent = lv;
      doc.getElementById('hqBits').textContent = b + '-bit · ' + lv + ' levels';
      doc.getElementById('hqSq').textContent = fmt(sqnrDb(xs, q), 1) + ' dB';
    }
    rg.addEventListener('input', draw); draw();
  }

  if (root.MOLabsExtra) for (var xk in root.MOLabsExtra) LABS[xk] = root.MOLabsExtra[xk];
  root.MOLabs = LABS;
  function mount() {
    Array.prototype.forEach.call(doc.querySelectorAll('.lab[data-lab]'), function (host) {
      var f = LABS[host.getAttribute('data-lab')]; if (!f) return;
      try { f(host); } catch (e) { host.innerHTML = '<p class="lab-note">This lab failed to start: ' + esc(e.message) + '</p>'; }
    });
    hero();
  }
  if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', mount); else mount();
})(typeof window !== 'undefined' ? window : this);
