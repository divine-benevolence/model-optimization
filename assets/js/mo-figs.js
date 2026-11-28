/* ==========================================================================
   Model Optimization — figures
   MOFigs.algo[name](box, stage, lineIndex): visuals synced to algorithm plates.
   <div class="fig" data-fig="name"> : standalone theme-aware SVG figures.
   Colours are CSS custom properties, so every figure follows the theme and accent.
   ========================================================================== */
(function () {
  'use strict';
  var K = window.MOKit, Pure = window.MOPure;
  if (!K || !Pure) return;
  var R = K.R, L = K.L, T = K.T, P = K.P, fmt = K.fmt;
  function svg(w, h, inner, label) { return '<svg viewBox="0 0 ' + w + ' ' + h + '" role="img" aria-label="' + (label || '') + '">' + inner + '</svg>'; }
  function legend(x, y, items) { var s = ''; items.forEach(function (it, i) { s += R(x + i * 118, y - 8, 10, 10, it[0], { rx: 2, op: it[2] == null ? 1 : it[2] }) + T(x + i * 118 + 14, y + 1, it[1]); }); return s; }
  var A = {};

  // GPTQ: columns sweep left → right; error flows right.  stage: 0 FP · 1 Hessian · 2 col j · 3 propagate · 4 block done · 5 lazy update · 6 done
  function gptqLike(box, s, sparse) {
    var rows = 6, cols = 12, cw = 22, ch = 16, x0 = 6, y0 = 22, j = 3, out = '', r = Pure.rng(4);
    var cur = s >= 2 && s <= 3 ? j : -1, done = s <= 1 ? 0 : s === 2 || s === 3 ? j : s === 4 ? 8 : s === 5 ? 8 : 12;
    for (var a = 0; a < rows; a++) for (var b = 0; b < cols; b++) {
      var v = r(), fill = 'var(--ink-4)', op = 0.25 + 0.4 * v;
      if (b < done) { fill = 'var(--acc)'; op = 0.9; if (sparse && (a + b * 3) % 2 === 0) { fill = 'var(--sunk)'; op = 1; } }
      else if (b === cur) { fill = 'var(--acc)'; op = 0.55; }
      else if ((s === 3 && b > j && b < 8) || (s === 5 && b >= 8)) { fill = 'var(--c1)'; op = 0.35 + 0.4 * v; }
      out += R(x0 + b * cw, y0 + a * ch, cw - 2, ch - 2, fill, { op: op, rx: 2 });
    }
    out += T(x0, 14, sparse ? 'W (rows = outputs, columns = inputs) · mask chosen column by column' : 'W (rows = outputs, columns = inputs) · block B = 8 columns');
    out += L(x0 + 8 * cw - 1, y0 - 4, x0 + 8 * cw - 1, y0 + rows * ch + 2, 'var(--ink-3)', { dash: '3 2' });
    if (s === 1) out += T(x0 + cols * cw + 10, y0 + 30, 'H = 2XXᵀ + λI') + T(x0 + cols * cw + 10, y0 + 46, 'U = chol(H⁻¹)ᵀ');
    if (s === 3) out += P('M' + (x0 + j * cw + 11) + ',' + (y0 + rows * ch + 8) + ' C' + (x0 + j * cw + 40) + ',' + (y0 + rows * ch + 26) + ' ' + (x0 + 7 * cw) + ',' + (y0 + rows * ch + 26) + ' ' + (x0 + 7 * cw + 11) + ',' + (y0 + rows * ch + 8), 'var(--c1)', { w: 1.5 }) + T(x0 + j * cw + 30, y0 + rows * ch + 36, '− err · U[j, j+1:]', { fill: 'var(--c1)' });
    out += legend(x0, 150, [['var(--acc)', sparse ? 'kept, quantized' : 'quantized', 0.9], ['var(--c1)', 'received error', 0.6], ['var(--ink-4)', 'untouched FP', 0.5]]);
    box.innerHTML = svg(400, 160, out, 'GPTQ column sweep');
  }
  A.gptq = function (box, s) { gptqLike(box, s, false); };
  A.sparsegpt = function (box, s) { gptqLike(box, s, true); };

  // SmoothQuant: per-channel |X| and |W| maxima before/after migration.  stage 0 before · 1 compute s · 2 after
  A.smooth = function (box, s) {
    var xm = [1.1, 0.9, 14, 1.3, 0.8, 1.0, 9, 1.2], wm = [0.4, 0.5, 0.45, 0.35, 0.6, 0.5, 0.4, 0.55], al = 0.5, out = '';
    var sc = xm.map(function (x, i) { return Math.pow(x, al) / Math.pow(wm[i], 1 - al); });
    var X = s >= 2 ? xm.map(function (x, i) { return x / sc[i]; }) : xm, W = s >= 2 ? wm.map(function (w, i) { return w * sc[i]; }) : wm;
    var mx = Math.max.apply(null, X.concat(W)), bh = 100;
    function bars(vals, x0, col, label) { var o = T(x0, 12, label); vals.forEach(function (v, i) { var h = bh * v / mx; o += R(x0 + i * 20, 20 + bh - h, 15, h, col, { rx: 2, op: 0.85 }); }); return o; }
    out += bars(X, 6, 'var(--c5)', 'max |X| per input channel') + bars(W, 210, 'var(--c1)', 'max |W| per input channel');
    if (s === 1) out += T(6, 140, 's_j = max|X_j|^α / max|W_j|^(1−α),  α = 0.5', { fill: 'var(--acc)' });
    if (s >= 2) out += T(6, 140, 'X·diag(s)⁻¹ and diag(s)·W: both now ≈ flat — the product XW is unchanged', { fill: 'var(--acc)' });
    box.innerHTML = svg(400, 150, out, 'SmoothQuant scale migration');
  };

  // AWQ: salient channels found by activation magnitude, scaled before quantization.  stage 0 · 1 salient · 2 search s · 3 quantize
  A.awq = function (box, s) {
    var act = [0.6, 0.5, 3.8, 0.7, 0.4, 0.6, 0.5, 2.9, 0.5, 0.6], out = T(6, 12, 'mean |x| per input channel → saliency'), mx = 4;
    act.forEach(function (a, i) {
      var h = 60 * a / mx, sal = a > 2;
      out += R(6 + i * 26, 20 + 60 - h, 20, h, sal && s >= 1 ? 'var(--acc)' : 'var(--ink-4)', { rx: 2, op: sal && s >= 1 ? 0.95 : 0.6 });
      if (s >= 2 && sal) out += T(6 + i * 26 + 10, 96, '×s', { anchor: 'middle', fill: 'var(--acc)' });
    });
    if (s >= 2) out += T(6, 118, 'scale salient weight columns up by s = mean|x|^α, activations down by 1/s', {});
    if (s >= 3) out += T(6, 134, 'relative rounding error on those columns shrinks ≈ 1/s; grid search α ∈ [0, 1]', { fill: 'var(--c2)' });
    box.innerHTML = svg(400, 145, out, 'AWQ salient channel scaling');
  };

  // AdaRound: rectified sigmoid h(V) anneals to {0,1}.  stage 0 RTN · 1 init · 2 optimise · 3 anneal · 4 hard
  A.adaround = function (box, s) {
    var out = '', W = 380, y = 60, gx0 = 40, gx1 = 340, wv = 0.42;
    out += L(gx0 - 20, y, gx1 + 20, y, 'var(--rule-2)') + L(gx0, y - 8, gx0, y + 8, 'var(--ink-3)', { w: 2 }) + L(gx1, y - 8, gx1, y + 8, 'var(--ink-3)', { w: 2 });
    out += T(gx0, y + 24, '⌊w/s⌋', { anchor: 'middle' }) + T(gx1, y + 24, '⌊w/s⌋ + 1', { anchor: 'middle' });
    var h = [wv, wv, 0.55, 0.8, 1][Math.min(s, 4)], hx = gx0 + (gx1 - gx0) * h, wx = gx0 + (gx1 - gx0) * wv;
    out += L(wx, y - 16, wx, y + 4, 'var(--ink-2)', { dash: '2 2' }) + T(wx, y - 20, 'w/s', { anchor: 'middle' });
    if (s === 0) out += T(gx0, 112, 'round-to-nearest picks ⌊w/s⌋ (0.42 < 0.5) for every weight independently', {});
    else { out += '<circle cx="' + hx.toFixed(1) + '" cy="' + y + '" r="6" style="fill:var(--acc)"/>' + T(hx, y - 12, 'h(V)', { anchor: 'middle', fill: 'var(--acc)' }); }
    if (s >= 1) out += T(gx0, 112, ['', 'h(V) initialised so that w̃ = w exactly', 'minimise ‖WX − W̃X‖² + λ·Σ(1 − |2h − 1|^β)', 'β anneals 20 → 2: the regulariser pushes h to 0 or 1', 'hard rounding: this weight rounds UP — it reduces the layer’s output error'][Math.min(s, 4)], { fill: 'var(--ink-2)' });
    box.innerHTML = svg(W, 125, out, 'AdaRound rounding variable');
  };

  // CLE: per-channel weight ranges of two consecutive layers, before/after.  stage 0 · 1 ranges · 2 scale · 3 after
  A.cle = function (box, s) {
    var r1 = [8.0, 0.6, 2.5, 0.3, 5.0, 1.2], r2 = [0.5, 3.0, 1.0, 4.0, 0.6, 1.5], out = '';
    var sc = r1.map(function (a, i) { return Math.sqrt(a / r2[i]); });
    var A1 = s >= 3 ? r1.map(function (a, i) { return a / sc[i]; }) : r1, A2 = s >= 3 ? r2.map(function (b, i) { return b * sc[i]; }) : r2, mx = 8;
    function bars(v, x0, col, lab) { var o = T(x0, 12, lab); v.forEach(function (x, i) { var h = 90 * x / mx; o += R(x0 + i * 26, 20 + 90 - h, 20, h, col, { rx: 2, op: 0.85 }); }); return o; }
    out += bars(A1, 6, 'var(--c1)', 'layer 1: range of output channel i') + bars(A2, 210, 'var(--c2)', 'layer 2: range of input channel i');
    if (s === 2) out += T(6, 130, 'sᵢ = √(r₁ᵢ / r₂ᵢ):  W₁ᵢ ← W₁ᵢ / sᵢ ,  W₂[:, i] ← sᵢ · W₂[:, i]', { fill: 'var(--acc)' });
    if (s >= 3) out += T(6, 130, 'ranges equalised: rᵢ = √(r₁ᵢ r₂ᵢ) on both sides — one per-tensor scale now fits', { fill: 'var(--acc)' });
    box.innerHTML = svg(400, 140, out, 'Cross-layer equalization');
  };

  // Wanda: score = |W| · ‖X_j‖, compare within each output row.  stage 0 · 1 norms · 2 scores · 3 prune per row
  A.wanda = function (box, s) {
    var r = Pure.rng(8), rows = 5, cols = 10, xn = [], W = [], i, j, out = '';
    for (j = 0; j < cols; j++) xn.push(j === 2 || j === 7 ? 3.5 : 0.6 + r() * 0.8);
    for (i = 0; i < rows; i++) { var row = []; for (j = 0; j < cols; j++) row.push(Math.abs(Pure.randn(r))); W.push(row); }
    for (i = 0; i < rows; i++) {
      var sc = W[i].map(function (w, k) { return w * (s >= 2 ? xn[k] : 1); }), sorted = sc.slice().sort(function (a, b) { return a - b; }), thr = sorted[Math.floor(cols / 2) - 1];
      for (j = 0; j < cols; j++) {
        var keep = s < 3 || sc[j] > thr, v = sc[j] / (s >= 2 ? 6 : 2.5);
        out += R(60 + j * 24, 22 + i * 20, 22, 18, keep ? 'var(--acc)' : 'var(--sunk)', { op: keep ? Math.min(1, 0.25 + v) : 1, rx: 2 });
      }
    }
    if (s >= 1) for (j = 0; j < cols; j++) out += R(60 + j * 24, 128, 22, 4 + 8 * xn[j], 'var(--c1)', { rx: 2, op: 0.8 });
    out += T(0, 14, s >= 2 ? 'score = |W| · ‖X‖' : '|W|') + (s >= 1 ? T(0, 140, '‖X_j‖') : '');
    if (s >= 3) out += T(310, 60, 'prune lowest 50 %', { fill: 'var(--acc)' }) + T(310, 74, 'within each row');
    box.innerHTML = svg(400, 168, out, 'Wanda pruning scores');
  };

  // Rotation: outlier vector before/after Hadamard.  stage 0 · 1 fold · 2 online · 3 quantize
  A.rotate = function (box, s) {
    var r = Pure.rng(3), v = new Float64Array(32), i, out = '';
    for (i = 0; i < 32; i++) v[i] = Pure.randn(r); v[5] = 14; v[20] = -10;
    var x = s >= 1 ? Pure.fwht(v) : v, mx = 14;
    for (i = 0; i < 32; i++) { var h = 50 * x[i] / mx; out += R(10 + i * 11.5, h > 0 ? 60 - h : 60, 9, Math.abs(h), s >= 1 ? 'var(--acc)' : (Math.abs(v[i]) > 5 ? 'var(--c5)' : 'var(--ink-3)'), { op: 0.85 }); }
    out += L(8, 60, 380, 60, 'var(--rule-2)');
    out += T(10, 128, s === 0 ? 'residual-stream activations: two outlier channels set the INT4 scale' : s === 1 ? 'x·H: same norm, energy spread evenly (kurtosis ' + fmt(Pure.kurtosis(x), 1) + ')' : s === 2 ? 'online Hadamard before down_proj and on K/V keeps every matmul input flat' : 'quantize the rotated tensors; Hᵀ is folded into the next weight', { fill: s ? 'var(--acc)' : 'var(--ink-2)' });
    box.innerHTML = svg(390, 136, out, 'Hadamard rotation');
  };

  // STE: forward staircase vs straight-through gradient.  stage 0 forward · 1 backward
  A.ste = function (box, s) {
    var out = '', x0 = 20, x1 = 370, y0 = 110, y1 = 10, c = 1, b = 2, n = Math.pow(2, b - 1) - 1;
    var X = function (v) { return x0 + (x1 - x0) * (v + 1.6) / 3.2; }, Y = function (v) { return y0 - (y0 - y1) * (v + 1.6) / 3.2; };
    out += L(x0, Y(0), x1, Y(0), 'var(--rule-2)') + L(X(0), y0, X(0), y1, 'var(--rule-2)');
    var d = '', prev = null;
    for (var i = 0; i <= 320; i++) { var v = -1.6 + 3.2 * i / 320, q = Pure.qSym(v, c, b); d += (i ? (q !== prev ? 'V' + Y(q).toFixed(1) + 'H' : 'H') + X(v).toFixed(1) : 'M' + X(v).toFixed(1) + ',' + Y(q).toFixed(1)); prev = q; }
    out += P(d, 'var(--acc)', { w: 2 }) + T(x1, 22, 'forward: q(x) = s·clip(round(x/s))', { anchor: 'end', fill: 'var(--acc)' });
    if (s >= 1) { out += P('M' + X(-c).toFixed(1) + ',' + Y(-c).toFixed(1) + 'L' + X(c).toFixed(1) + ',' + Y(c).toFixed(1), 'var(--c1)', { w: 1.5 }); out += P('M' + X(-1.6) + ',' + Y(0) + 'H' + X(-c) + 'M' + X(c) + ',' + Y(0) + 'H' + X(1.6), 'var(--c1)', { w: 1.5 }); out += T(x1, 38, 'backward (STE): ∂q/∂x = 1 inside the clip range, 0 outside', { anchor: 'end', fill: 'var(--c1)' }); }
    box.innerHTML = svg(390, 120, out, 'Straight-through estimator');
  };

  // LoRA: frozen W plus low-rank BA.  stage 0 frozen · 1 init · 2 train · 3 merge
  A.lora = function (box, s) {
    var out = '';
    out += R(10, 20, 110, 110, 'var(--ink-4)', { op: 0.3, rx: 4 }) + T(65, 80, 'W (frozen)', { anchor: 'middle' }) + T(65, 145, 'd × k', { anchor: 'middle' });
    out += T(135, 80, '+', { size: 18 });
    out += R(160, 20, 14, 110, s >= 2 ? 'var(--acc)' : 'var(--c1)', { op: s >= 1 ? 0.8 : 0.2, rx: 3 }) + T(167, 145, 'B d×r', { anchor: 'middle' });
    out += R(184, 20, 110, 14, 'var(--c2)', { op: s >= 1 ? 0.8 : 0.2, rx: 3 }) + T(239, 50, 'A r×k', { anchor: 'middle' });
    if (s === 1) out += T(184, 100, 'A ~ Kaiming, B = 0 → ΔW = 0 at step 0', { fill: 'var(--acc)' });
    if (s === 2) out += T(184, 100, 'only r(d + k) parameters receive gradients', { fill: 'var(--acc)' });
    if (s >= 3) out += T(184, 100, 'W′ = W + (α/r)·BA — zero extra inference cost', { fill: 'var(--acc)' });
    box.innerHTML = svg(400, 155, out, 'LoRA update');
  };

  // ToMe: bipartite soft matching.  stage 0 · 1 split · 2 match · 3 merge
  A.tome = function (box, s) {
    var out = '', n = 8, i;
    for (i = 0; i < n; i++) {
      var isA = i % 2 === 0, x = 20 + i * 45, y = s >= 1 ? (isA ? 30 : 100) : 65;
      var merged = s >= 3 && isA && (i === 0 || i === 4);
      if (!merged) out += '<circle cx="' + x + '" cy="' + y + '" r="12" style="fill:' + (isA ? 'var(--c1)' : 'var(--c2)') + ';opacity:.8"/>' + T(x, y + 4, 't' + i, { anchor: 'middle', fill: 'var(--bg)' });
      if (s === 2 && isA) { var tgt = i + 1 < n ? i + 1 : i - 1; out += L(x, y + 12, 20 + tgt * 45, 88, i === 0 || i === 4 ? 'var(--acc)' : 'var(--rule-2)', { w: i === 0 || i === 4 ? 2 : 1 }); }
    }
    out += T(10, 140, ['8 tokens enter the block', 'alternate tokens into sets A (top) and B (bottom)', 'each A token finds its most similar B token (cosine of keys); keep the r best edges', 'merge the r = 2 matched pairs by (size-weighted) averaging: 8 → 6 tokens'][Math.min(s, 3)], {});
    box.innerHTML = svg(390, 150, out, 'Token merging');
  };

  // Spec decoding: draft k tokens, verify in one pass.  stage 0 · 1 draft · 2 verify · 3 accept
  A.spec = function (box, s) {
    var out = '', toks = ['The', 'cat', 'sat', 'on', 'a'], ok = [1, 1, 1, 0, 0];
    toks.forEach(function (t, i) {
      var x = 10 + i * 74, col = s >= 3 ? (ok[i] ? 'var(--c2)' : 'var(--c5)') : s >= 1 ? 'var(--c1)' : 'var(--ink-4)';
      out += R(x, 30, 66, 30, col, { op: s >= 1 ? 0.75 : 0.25, rx: 5 }) + T(x + 33, 50, t, { anchor: 'middle', fill: 'var(--bg)' });
    });
    if (s >= 2) out += R(10, 72, 362, 16, 'var(--acc)', { op: 0.25, rx: 3 }) + T(191, 84, 'target model scores all 5 positions in ONE forward pass', { anchor: 'middle' });
    out += T(10, 112, ['', 'draft model proposes k = 5 tokens autoregressively (cheap)', 'verification costs about the same as one normal decode step (memory-bound)', 'accept the longest prefix that passes rejection sampling (3) + 1 corrected token → 4 tokens for 1 step'][Math.min(s, 3)], {});
    box.innerHTML = svg(390, 122, out, 'Speculative decoding');
  };

  // Dataflow vs NPU: two timelines.  stage 0 · 1 npu · 2 dataflow
  A.fold = function (box, s) {
    var out = '', layers = [['L1', 4], ['L2', 8], ['L3', 2], ['L4', 6]], tot = 20;
    layers.forEach(function (l, i) { var pe = Math.max(1, Math.round(16 * l[1] / tot)); out += R(10, 14 + i * 26, 30 * pe / 2, 20, 'var(--acc)', { op: 0.3 + 0.15 * i, rx: 3 }) + T(14 + 30 * pe / 2, 28 + i * 26, l[0] + ': ' + l[1] + ' M MAC → PE×SIMD ∝ ' + pe, {}); });
    out += T(10, 124, s >= 1 ? 'fold each layer so cycles = MACs / (PE·SIMD) are equal → II balanced' : 'per-layer work', { fill: s >= 1 ? 'var(--acc)' : 'var(--ink-2)' });
    box.innerHTML = svg(390, 132, out, 'Dataflow folding');
  };

  // ======================================================== standalone ==
  var F = {};
  F.affine = function (el) {
    var mode = el.getAttribute('data-mode') || 'both', out = '', W = 560;
    function panel(y, sym) {
      var lo = sym ? -2 : -0.6, hi = 2.4, o = '', n = sym ? 14 : 15, x0 = 40, x1 = 520;
      var rmin = sym ? -Math.max(Math.abs(lo), hi) : lo, rmax = sym ? Math.max(Math.abs(lo), hi) : hi;
      var X = function (v) { return x0 + (x1 - x0) * (v - (sym ? rmin : rmin)) / (rmax - rmin); };
      o += T(0, y - 30, sym ? 'symmetric 4-bit (levels −7…7): z = 0, range ±max|x| — codes below −2 are never used' : 'asymmetric 4-bit (levels 0…15): s = (max − min)/15, z = round(−min/s) — every code lands on data', { fill: 'var(--ink-2)' });
      o += L(x0, y - 12, x1, y - 12, 'var(--ink-3)') + T(x0 - 6, y - 9, 'ℝ', { anchor: 'end' });
      o += R(X(lo), y - 18, X(hi) - X(lo), 12, 'var(--c1)', { op: 0.25, rx: 2 }) + T(X(lo), y - 22, 'data [' + lo + ', ' + hi + ']');
      o += L(x0, y + 22, x1, y + 22, 'var(--ink-3)') + T(x0 - 6, y + 25, 'ℤ', { anchor: 'end' });
      for (var q = 0; q <= n; q++) {
        var v = rmin + (rmax - rmin) * q / n, x = X(v), inside = v >= lo - 1e-9 && v <= hi + 1e-9;
        o += L(x, y - 12, x, y + 22, inside ? 'var(--acc)' : 'var(--rule-2)', { w: inside ? 1.2 : 1, dash: inside ? null : '2 2' });
        o += T(x, y + 36, String(sym ? q - 7 : q), { anchor: 'middle', size: 9 });
      }
      return o;
    }
    out += panel(50, true) + panel(140, false);
    el.innerHTML = svg(W, 190, out, 'Symmetric and asymmetric affine quantization');
  };
  F.gran = function (el) {
    var out = '', kinds = [['per-tensor', 0], ['per-channel (row)', 1], ['per-group (g = 4 along input)', 2]];
    kinds.forEach(function (k, p) {
      var x0 = 10 + p * 185, cols = ['var(--c1)', 'var(--c2)', 'var(--c4)', 'var(--c6)', 'var(--c5)', 'var(--acc)'];
      out += T(x0, 12, k[0]);
      for (var i = 0; i < 6; i++) for (var j = 0; j < 8; j++) {
        var c = k[1] === 0 ? 'var(--c1)' : k[1] === 1 ? cols[i] : cols[(i * 2 + Math.floor(j / 4)) % cols.length];
        out += R(x0 + j * 20, 20 + i * 18, 18, 16, c, { op: k[1] === 2 && Math.floor(j / 4) % 2 ? 0.45 : 0.7, rx: 2 });
      }
      out += T(x0, 140, k[1] === 0 ? '1 scale' : k[1] === 1 ? '6 scales (one per output)' : '12 scales (one per 4 inputs per row)', { fill: 'var(--ink-3)' });
    });
    el.innerHTML = svg(560, 150, out, 'Quantization granularity');
  };
  F.mxblock = function (el) {
    var out = '', y = 20;
    function block(y, n, label, scale, col) {
      var o = T(0, y + 13, label), w = 470 / 32;
      for (var i = 0; i < 32; i++) { o += R(90 + i * w, y, w - 1.5, 18, 'var(--c3)', { op: 0.55, rx: 1.5 }); if (i % n === 0) o += R(90 + i * w, y - 9, n * w - 1.5, 6, col, { rx: 1.5 }); }
      o += T(90, y + 34, scale, { fill: col }); return o;
    }
    out += block(y + 10, 32, 'MXFP4', 'one E8M0 (power-of-two) scale per 32 E2M1 values → 4.25 bits/value', 'var(--c4)');
    out += block(y + 70, 16, 'NVFP4', 'one FP8 E4M3 scale per 16 values (+ one FP32 per tensor) → 4.5 bits/value', 'var(--acc)');
    out += block(y + 130, 32, 'MXFP8', 'one E8M0 scale per 32 E4M3/E5M2 values → 8.25 bits/value', 'var(--c1)');
    el.innerHTML = svg(570, 200, out, 'Block-scaled formats');
  };
  F.systolic = function (el) {
    var out = '', n = 4, x0 = 120, y0 = 30, c = 44;
    for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) out += R(x0 + j * c, y0 + i * c, c - 8, c - 8, 'var(--acc)', { op: 0.18, rx: 5, stroke: 'var(--acc)' }) + T(x0 + j * c + 18, y0 + i * c + 22, 'w' + i + j, { anchor: 'middle', size: 9 });
    for (var r = 0; r < n; r++) { out += T(x0 - 14, y0 + r * c + 22, 'x' + r + ' →', { anchor: 'end' }); }
    for (var q = 0; q < n; q++) out += T(x0 + q * c + 18, y0 + n * c + 10, '↓ y' + q, { anchor: 'middle' });
    out += T(330, 50, 'weight-stationary:') + T(330, 66, 'weights preloaded in PEs,') + T(330, 82, 'activations flow right,') + T(330, 98, 'partial sums flow down.') + T(330, 124, 'Re-tile when the layer') + T(330, 140, 'is larger than the array.');
    el.innerHTML = svg(560, 220, out, 'Weight-stationary systolic array');
  };
  F.archs = function (el) {
    var out = '';
    out += T(0, 14, 'NPU overlay (time-multiplexed)', { fill: 'var(--ink)' });
    out += R(0, 24, 120, 80, 'var(--c1)', { op: 0.18, rx: 6, stroke: 'var(--c1)' }) + T(60, 60, 'PE array', { anchor: 'middle' }) + T(60, 76, 'runs L1, then L2…', { anchor: 'middle', size: 9 });
    out += R(135, 24, 90, 80, 'var(--c4)', { op: 0.18, rx: 6, stroke: 'var(--c4)' }) + T(180, 60, 'SRAM tiles', { anchor: 'middle' });
    out += R(0, 120, 225, 26, 'var(--ink-4)', { op: 0.25, rx: 4 }) + T(112, 137, 'DRAM: weights + spilled activations', { anchor: 'middle' });
    out += L(60, 104, 60, 120, 'var(--ink-3)') + L(180, 104, 180, 120, 'var(--ink-3)');
    out += T(290, 14, 'Spatial dataflow (one engine per layer)', { fill: 'var(--ink)' });
    for (var i = 0; i < 4; i++) { var w = [50, 70, 34, 56][i]; out += R(290 + [0, 56, 132, 172][i], 40, w, 50, 'var(--acc)', { op: 0.2 + i * 0.08, rx: 6, stroke: 'var(--acc)' }) + T(290 + [0, 56, 132, 172][i] + w / 2, 70, 'L' + (i + 1), { anchor: 'middle' }); }
    out += T(290, 112, 'activations stream engine→engine through FIFOs;') + T(290, 128, 'weights live next to their engine; area ∝ work;') + T(290, 144, 'throughput = clock ÷ slowest stage.');
    el.innerHTML = svg(560, 156, out, 'NPU overlay vs spatial dataflow');
  };
  F.stages = function (el) {
    var st = ['design', 'structural', 'recovery', 'graph prep', 'transform', 'sparsify', 'quantize', 'train-aware', 'compile', 'runtime'];
    var ex = ['NAS · compact blocks · GQA', 'prune width/depth/experts · SVD', 'KD · LoRA', 'BN fold · reparam fuse', 'CLE · Smooth · rotate', 'SparseGPT · Wanda · 2:4', 'calibrate · GPTQ · AWQ · FP4', 'QAT · QAD · LSQ', 'fuse · layout · tune · map', 'KV quant · spec-decode · ToMe'];
    var out = '', cols = ['var(--c4)', 'var(--c4)', 'var(--c2)', 'var(--c5)', 'var(--c1)', 'var(--c3)', 'var(--c1)', 'var(--c2)', 'var(--c5)', 'var(--c6)'];
    st.forEach(function (s, i) { var x = 4 + (i % 5) * 112, y = i < 5 ? 10 : 92; out += R(x, y, 104, 62, cols[i], { op: 0.14, rx: 7, stroke: cols[i] }) + T(x + 8, y + 18, i + ' · ' + s, { fill: 'var(--ink)' }); var words = ex[i].split(' · '); words.forEach(function (w, k) { out += T(x + 8, y + 34 + k * 12, w, { size: 9 }); }); if (i % 5 < 4) out += T(x + 106, y + 36, '›', {}); });
    out += T(560, 172, 'order of application, top-left to bottom-right', { anchor: 'end' });
    el.innerHTML = svg(564, 178, out, 'The ten pipeline stages');
  };

  window.MOFigs = { algo: A, fig: F };
  Array.prototype.forEach.call(document.querySelectorAll('.fig[data-fig]'), function (el) { var f = F[el.getAttribute('data-fig')]; if (f) try { f(el); } catch (e) { el.textContent = 'Figure failed: ' + e.message; } });
  document.dispatchEvent(new CustomEvent('mo:figs-ready'));
})();
