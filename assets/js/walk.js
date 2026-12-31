/* walk.js: step-by-step walkthroughs with real tensors.
   The same file in every guide: change it everywhere at once.

   Markdown:  <details class="walk" data-walk="PACK/ID"><summary>Title</summary></details>
   A walkthrough stays closed until the reader opens it. On first opening, walk-PACK.js is loaded from this folder,
   and the body is drawn: first every step with its formula and variables, then the same steps on numbers.

   A pack calls WALK.add(id, {
     t: title, task: one or two sentences, note: closing remark (optional),
     ctl:   [{ k, label, v: default, o: [[value, label], ...] }],
     given: c => ({ name: [value, definition, opt] }),
     run:   (g, c, s) => { s(title, formula, reads, writes, say, cell) ... }
   })
   reads   names of the tensors the step uses
   writes  { name: [value, definition, opt] }; a name that exists already is shown as changed, before and after
   opt     a dtype string, or { ty, d: decimals, r: row labels, c: column labels, hl: (i, j) => mark this cell, fix: not editable,
             ch: [height, width]: every row is one channel of that size; channels are drawn as a stack, one in front, the others behind }
   say     the formula with the numbers put in
   cell    (i, j) => arithmetic of one cell of the first array written, or { name: (i, j) => ... }
   A formula is drawn with the tensors themselves in the places of their names: "V = @{W}{s}" shows the values of W above those of s, and
   gives the values of V. So write formulas with the names used in given and writes. Separate equations with a comma and three spaces.
   Tensors that a step reads but its formula does not name are shown above it.
   Markup in names, formulas and text: x_i  x_{ab}  x^2  x^{ab}  @{top}{bottom} for a fraction. */
(function (root) {
  'use strict';
  var DEFS = {}, W = { defs: DEFS };
  W.add = function (id, d) { d.id = id; DEFS[id] = d; };

  /* ---------- arithmetic shared by the packs ---------- */
  var h = W.h = {};
  h.is2 = function (a) { return Array.isArray(a) && Array.isArray(a[0]); };
  h.map = function (a, f) { return h.is2(a) ? a.map(function (r, i) { return r.map(function (x, j) { return f(x, i, j); }); }) : Array.isArray(a) ? a.map(function (x, i) { return f(x, 0, i); }) : f(a, 0, 0); };
  h.zip = function (a, b, f) { return h.map(a, function (x, i, j) { return f(x, h.is2(b) ? b[i][j] : Array.isArray(b) ? b[j] : b, i, j); }); };
  h.flat = function (a) { return h.is2(a) ? [].concat.apply([], a) : Array.isArray(a) ? a.slice() : [a]; };
  h.sum = function (a) { return h.flat(a).reduce(function (s, x) { return s + x; }, 0); };
  h.mean = function (a) { return h.sum(a) / h.flat(a).length; };
  h.min = function (a) { return Math.min.apply(null, h.flat(a)); };
  h.max = function (a) { return Math.max.apply(null, h.flat(a)); };
  h.amax = function (a) { return h.max(h.flat(a).map(Math.abs)); };
  h.std = function (a) { var m = h.mean(a); return Math.sqrt(h.mean(h.flat(a).map(function (x) { return (x - m) * (x - m); }))); };
  h.mse = function (a, b) { return h.mean(h.zip(a, b, function (x, y) { return (x - y) * (x - y); })); };
  h.T = function (m) { return m[0].map(function (_, j) { return m.map(function (r) { return r[j]; }); }); };
  h.dot = function (a, b) { return a.reduce(function (s, x, i) { return s + x * b[i]; }, 0); };
  h.mul = function (A, B) { var Bt = h.T(B); return A.map(function (r) { return Bt.map(function (c) { return h.dot(r, c); }); }); };
  h.eye = function (n) { return h.range(n).map(function (i) { return h.range(n).map(function (j) { return i === j ? 1 : 0; }); }); };
  h.range = function (n) { var a = []; for (var i = 0; i < n; i++) a.push(i); return a; };
  h.clip = function (x, a, b) { return Math.min(b, Math.max(a, x)); };
  h.rne = function (x) { var f = Math.floor(x), d = x - f; return Math.abs(d - 0.5) < 1e-9 ? (f % 2 === 0 ? f : f + 1) : Math.round(x); };
  h.softmax = function (r) { var m = Math.max.apply(null, r), e = r.map(function (x) { return Math.exp(x - m); }), s = h.sum(e); return e.map(function (x) { return x / s; }); };
  h.round = function (x, d) { var p = Math.pow(10, d); return Math.round(x * p) / p; };
  h.norm = function (a) { return Math.sqrt(h.sum(h.flat(a).map(function (x) { return x * x; }))); };
  h.inv = function (A) { /* Gauss-Jordan with pivoting */
    var n = A.length, M = A.map(function (r, i) { return r.concat(h.eye(n)[i]); });
    for (var c = 0; c < n; c++) {
      var p = c; for (var r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      var t = M[c]; M[c] = M[p]; M[p] = t; var d = M[c][c];
      M[c] = M[c].map(function (x) { return x / d; });
      for (r = 0; r < n; r++) if (r !== c) { var f = M[r][c]; M[r] = M[r].map(function (x, k) { return x - f * M[c][k]; }); }
    }
    return M.map(function (r) { return r.slice(n); });
  };
  h.svd1 = function (A) { /* leading singular triplet by power iteration */
    var v = A[0].map(function (_, i) { return 1 / (i + 1); }), At = h.T(A), u, s = 0;
    for (var k = 0; k < 400; k++) { u = A.map(function (r) { return h.dot(r, v); }); s = h.norm(u); if (!s) break; u = u.map(function (x) { return x / s; }); v = At.map(function (r) { return h.dot(r, u); }); s = h.norm(v); v = v.map(function (x) { return x / s; }); }
    return { u: u, s: s, v: v };
  };
  h.svd = function (A, k) { var R = A, o = []; for (var i = 0; i < k; i++) { var t = h.svd1(R); o.push(t); R = R.map(function (r, a) { return r.map(function (x, b) { return x - t.s * t.u[a] * t.v[b]; }); }); } return o; };

  /* quantizers used by several packs */
  h.sq = function (A, s, b) { var m = Math.pow(2, b - 1) - 1; return h.map(A, function (x) { return h.clip(h.rne(x / s), -m, m); }); };   /* symmetric integer codes */
  h.fq = function (A, s, b) { return h.map(h.sq(A, s, b), function (q) { return q * s; }); };                                              /* the same, back in real numbers */
  function fp(x, mb, emin, top) { if (!x) return 0; var a = Math.abs(x), q = Math.pow(2, Math.max(Math.floor(Math.log2(a) + 1e-12), emin) - mb); return Math.sign(x) * Math.min(h.rne(a / q) * q, top); }
  h.fp8 = function (x) { return fp(x, 3, -6, 448); };     /* E4M3 */
  h.fp4 = function (x) { return fp(x, 1, 0, 6); };        /* E2M1 */
  h.fp16 = function (x) { var r = fp(x, 10, -14, Infinity); return Math.abs(r) > 65504 ? Math.sign(x) * Infinity : r; };
  h.erf = function (x) { var t = 1 / (1 + 0.3275911 * Math.abs(x)), y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x >= 0 ? y : -y; };
  h.hess = function (X, d) { var H = h.map(h.mul(h.T(X), X), function (x) { return 2 * x / X.length; }), l = d * h.mean(H.map(function (r, i) { return r[i]; })); return H.map(function (r, i) { return r.map(function (x, j) { return x + (i === j ? l : 0); }); }); };

  /* Real numbers: ResNet-18 (timm resnet18.a1_in1k), layer1.0.conv1, rounded to 3 decimals.
     K: the 3 x 3 kernels from input channel 58 to output channels 28, 29, 37, 31, one per row.
     A: the centre weights from input channels 56, 8, 30, 61 to output channels 56, 7, 16, 40.
     X: what those four input channels hold at 8 positions of a cat photograph. P: a 4 x 6 patch of channel 8. */
  W.R18 = {
    K: [[0.132, 0.164, 0.135, 0.179, 0.177, 0.165, 0.129, 0.144, 0.115], [0.077, -0.111, 0.045, 0.26, -0.226, 0.083, 0.205, -0.17, 0.049], [-0.254, 0.251, -0.31, 0.118, 0.946, 0.162, -0.414, 0.065, -0.425], [0.097, -0.499, -0.093, -0.453, -1.476, -0.885, 0.174, -0.438, 0.002]],
    A: [[0.25, 0.938, 0.211, -0.939], [0.208, 2.081, 0.936, -0.765], [0.14, -1.992, -0.838, 1.599], [-0.05, -0.913, -0.694, 0.604]],
    X: [[5.152, 5.216, 4.857, 4.394], [5.161, 4.989, 5.123, 4.331], [4.231, 3.741, 3.375, 4.847], [3.176, 7.337, 7.622, 3.143], [5.71, 4.633, 4.257, 4.245], [6.616, 6.319, 5.431, 3.556], [6.151, 5.887, 5.448, 4.483], [5.746, 4.705, 4.34, 4.252]],
    P: [[5.2, 5.253, 5.839, 6.967, 7.518, 7.518], [4.839, 4.855, 7.292, 7.292, 7.221, 7.283], [4.925, 5.565, 7.764, 7.921, 7.537, 7.242], [5.222, 6.246, 7.863, 7.921, 7.688, 7.377]]
  };

  /* ---------- numbers and markup ---------- */
  var n = h.n = function (x, d) {
    if (typeof x !== 'number') return String(x);
    if (!isFinite(x)) return x !== x ? 'NaN' : x > 0 ? '∞' : '−∞';
    if (d === undefined) d = 3;
    var a = Math.abs(x), s;
    if (a !== 0 && a < 0.5 * Math.pow(10, -d) && a > 1e-12) { var e = Math.floor(Math.log(a) / Math.LN10 + 1e-9); s = (a / Math.pow(10, e)).toFixed(1) + '·10^{' + (e < 0 ? '−' : '') + Math.abs(e) + '}'; }
    else if (a <= 1e-12) s = (0).toFixed(d);
    else s = a.toFixed(a >= 1e4 ? 0 : a >= 1000 ? Math.min(d, 1) : d);
    return (x < 0 && /[1-9]/.test(s) ? '−' : '') + s;
  };
  h.sg = function (x, d) { return x < 0 ? '− ' + n(-x, d) : '+ ' + n(x, d); };   /* for "a + b" with a signed b */
  h.list = function (a, d, m) { var f = h.flat(a); m = m || 6; return f.slice(0, m).map(function (x) { return n(x, d); }).join(', ') + (f.length > m ? ', …' : ''); };
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
  function group(s, i) { /* s[i] is '{'; returns [inside, index after '}'] */ var d = 0, j = i; for (; j < s.length; j++) { if (s[j] === '{') d++; else if (s[j] === '}' && --d === 0) break; } return [s.slice(i + 1, j), j + 1]; }
  var tx = W.tx = function (s) {
    s = String(s); var o = '', i = 0, g, t;
    while (i < s.length) {
      var ch = s[i];
      if (ch === '@' && s[i + 1] === '{') { g = group(s, i + 1); t = s[g[1]] === '{' ? group(s, g[1]) : ['', g[1]]; o += '<span class="wk-fr"><span>' + tx(g[0]) + '</span><span>' + tx(t[0]) + '</span></span>'; i = t[1]; }
      else if ((ch === '_' || ch === '^') && i > 0 && i + 1 < s.length && s[i + 1] !== ' ') {
        if (s[i + 1] === '{') { g = group(s, i + 1); } else { var m = /^[−-]?[A-Za-z0-9α-ω*′]/.exec(s.slice(i + 1)); g = m ? [m[0], i + 1 + m[0].length] : ['', i + 1]; }
        o += (ch === '_' ? '<sub>' : '<sup>') + tx(g[0]) + (ch === '_' ? '</sub>' : '</sup>'); i = g[1];
      } else { o += esc(ch); i++; }
    }
    return o;
  };

  /* ---------- running a walkthrough: no page needed, so tools/test_walks.js uses it too ---------- */
  function clone(v) { return Array.isArray(v) ? v.map(clone) : v; }
  function opt(o) { return !o ? {} : typeof o === 'string' ? { ty: o } : o; }
  function shape(v) { return h.is2(v) ? v.length + ' × ' + v[0].length : Array.isArray(v) ? '[' + v.length + ']' : typeof v === 'string' ? 'text' : 'scalar'; }
  var BITS = { float64: 64, float32: 32, bf16: 16, fp16: 16, fp8: 8, fp4: 4, int32: 32, int64: 64, int16: 16, int8: 8, uint8: 8, int6: 6, int4: 4, uint4: 4, int3: 3, uint3: 3, int2: 2, uint2: 2, ternary: 2, bool: 1, bit: 1 };
  W.bytes = function (v, ty) { return typeof v === 'string' || !BITS[ty] ? null : h.flat(v).length * BITS[ty] / 8; };
  W.defaults = function (d) { var c = {}; (d.ctl || []).forEach(function (k) { c[k.k] = k.v; }); return c; };
  W.exec = function (d, c, edits) {
    var given = d.given(c), mem = {}, order = [], steps = [], g = {};
    Object.keys(given).forEach(function (k) {
      var v = given[k], o = opt(v[2]), x = edits && edits[k] !== undefined ? clone(edits[k]) : clone(v[0]);
      mem[k] = { name: k, v: x, def: v[1], ty: o.ty || 'float32', o: o, born: 0, changed: [] }; order.push(k); g[k] = clone(x);
    });
    var givenNames = order.slice();
    d.run(g, c, function (t, f, reads, writes, say, cell) {
      var no = steps.length + 1, w = [];
      Object.keys(writes || {}).forEach(function (k) {
        var q = writes[k]; if (!Array.isArray(q) || q.length < 2 && !mem[k]) throw new Error(d.id + ', step ' + no + ': ' + k + ' needs [value, definition]');
        var o = opt(q[2]), old = mem[k], e = { name: k, v: clone(q[0]), def: q[1] || (old && old.def), ty: o.ty || (old ? old.ty : 'float32'), o: Object.assign({}, old ? old.o : {}, { hl: undefined }, o), born: old ? old.born : no, changed: old ? old.changed.concat(no) : [], before: old ? old.v : undefined };
        if (e.o.hl) { var fr = (h.is2(e.v) ? e.v : [[].concat(e.v)]).map(function (r, i) { return r.map(function (_, j) { return !!e.o.hl(i, j); }); }); e.o.hl = function (i, j) { return fr[i] && fr[i][j]; }; }   /* framed now, for the same reason */
        if (!e.o.ch && h.is2(e.v)) (reads || []).concat(old ? [k] : []).forEach(function (x) { var X = x === k ? old : mem[x]; if (X && X !== e && X.o.ch && X.v.length === e.v.length && X.v[0].length === e.v[0].length) { e.o = Object.assign({}, e.o, { ch: X.o.ch, r: e.o.r || X.o.r }); } });
        if (!old) order.push(k); mem[k] = e; w.push(e);
      });
      /* the arithmetic of the cells is written down now: later steps may change the variables it uses */
      var cells = {}, cf = typeof cell === 'function' ? {} : cell || {}; if (typeof cell === 'function') cf[(w.filter(function (T) { return Array.isArray(T.v); })[0] || w[0]).name] = cell;
      Object.keys(cf).forEach(function (k) { var T = mem[k]; if (!T || !writes[k]) throw new Error(d.id + ', step ' + no + ': cell text for ' + k + ', which this step does not write'); cells[k] = (h.is2(T.v) ? T.v : Array.isArray(T.v) ? [T.v] : [[T.v]]).map(function (r, i) { return r.map(function (_, j) { return cf[k](i, j); }); }); });
      var snap = {}; order.forEach(function (k) { snap[k] = mem[k]; });
      steps.push({ no: no, t: t, f: f, reads: (reads || []).map(function (k) { if (!mem[k]) throw new Error(d.id + ', step ' + no + ' reads ' + k + ', which does not exist yet'); return snap[k] && writes && writes[k] ? { name: k, v: snap[k].before, ty: snap[k].ty, o: snap[k].o, def: snap[k].def } : snap[k]; }), writes: w, say: say, cells: cells, mem: snap, order: order.slice() });
    });
    return { given: givenNames.map(function (k) { var v = given[k], o = opt(v[2]); return { name: k, v: edits && edits[k] !== undefined ? edits[k] : v[0], def: v[1], ty: o.ty || 'float32', o: o, born: 0, changed: [] }; }), steps: steps };
  };

  /* ---------- a formula as pieces: text, tensors, fractions ---------- */
  var LET = /[A-Za-z\u00c0-\u024f\u0370-\u03ff]/, MARK = /[\u0300-\u036f'\u2032*]/;
  W.parse = function (f, names) {
    names = names.slice().sort(function (a, b) { return b.length - a.length; });
    function run(t) {
      var out = [], buf = '', i = 0; function flush() { if (buf) out.push({ s: buf }); buf = ''; }
      while (i < t.length) {
        if (t[i] === '@' && t[i + 1] === '{') { var a = group(t, i + 1), b = t[a[1]] === '{' ? group(t, a[1]) : ['', a[1]], x = run(a[0]), y = run(b[0]); if (x.concat(y).some(function (k) { return k.n || k.f; })) { flush(); out.push({ f: [x, y] }); } else buf += t.slice(i, b[1]); i = b[1]; continue; }
        var nm = null, pv = i ? t[i - 1] : ' ';
        if (!LET.test(pv) && !MARK.test(pv) || i === 0) for (var k = 0; k < names.length; k++) {
          var N = names[k]; if (t.substr(i, N.length) !== N) continue; var nx = t[i + N.length] || ' ';
          if (LET.test(nx) || MARK.test(nx) || /[0-9(]/.test(nx) && LET.test(N[N.length - 1]) || N === 'e' && nx === '^') continue; nm = N; break;
        }
        var ix = !nm && !LET.test(pv) && !MARK.test(pv) && /^([^\s_^{}()\[\]]{1,2})_\{([^,{}]+),([^{}]*)\}/.exec(t.slice(i)); /* q_{x,i} is an element of q_x */
        if (ix) { var full = [ix[1] + '_' + ix[2], ix[1] + '_{' + ix[2] + '}'].filter(function (z) { return names.indexOf(z) >= 0; })[0]; if (full) { flush(); i += ix[0].length; var tq = t[i] === '^' && t[i + 1] === 'T'; if (tq) i += 2; out.push({ n: full, i: '[' + ix[3] + ']', T: tq }); continue; } }
        if (nm) {
          flush(); i += nm.length; var suf = '', g;
          if (t[i] === '_') { g = t[i + 1] === '{' ? group(t, i + 1) : [t[i + 1], i + 2]; suf += '_{' + g[0] + '}'; i = g[1]; }
          var tr = false; if (t[i] === '^' && t[i + 1] === 'T') { tr = true; i += 2; }
          out.push({ n: nm, i: suf, T: tr }); continue;
        }
        if ((t[i] === '_' || t[i] === '^') && t[i + 1] === '{') { var q = group(t, i + 1); buf += t.slice(i, q[1]); i = q[1]; continue; }
        if (t[i] === '_' || t[i] === '^') { buf += t.substr(i, 2); i += 2; continue; }
        buf += t[i++];
      }
      flush(); return out;
    }
    return String(f).split(/,\s{2,}/).map(function (e) {
      var d = 0, at = -1, op = ''; for (var i = 0; i < e.length; i++) { if (e[i] === '{' || e[i] === '(') d++; if (e[i] === '}' || e[i] === ')') d--; if (!d && e[i - 1] === ' ' && e[i + 1] === ' ' && /[=←]/.test(e[i])) { at = i; op = e[i]; break; } }
      return at < 0 ? { l: null, r: run(e), op: '' } : { l: run(e.slice(0, at - 1)), r: run(e.slice(at + 2)), op: op };
    });
  };

  root.WALK = W;
  if (typeof module !== 'undefined' && module.exports) { module.exports = W; return; }
  if (typeof document === 'undefined') return;

  /* ---------- drawing ---------- */
  var HERE = (document.currentScript && document.currentScript.src || '').replace(/[^\/]*$/, ''), loading = {};
  function load(pack, cb) {
    if (loading[pack] === true) return cb();
    if (loading[pack]) return loading[pack].push(cb);
    loading[pack] = [cb]; var s = document.createElement('script'); s.src = HERE + 'walk-' + pack + '.js'; s.charset = 'utf-8';
    s.onload = function () { var q = loading[pack]; loading[pack] = true; q.forEach(function (f) { f(); }); };
    s.onerror = function () { loading[pack].forEach(function (f) { f(new Error('load')); }); loading[pack] = null; };
    document.head.appendChild(s);
  }
  function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; }
  function isInt(ty) { return /^u?int|^bool|^bit|ternary/.test(ty); }
  function show(x, T) { return typeof x === 'boolean' ? (x ? '1' : '0') : typeof x === 'number' ? (T.o.d === undefined && (isInt(T.ty) || (T.ty === 'count')) ? n(x, 0) : n(x, T.o.d === undefined ? 3 : T.o.d)) : String(x); }
  function shp(T) { return T.o && T.o.ch && h.is2(T.v) ? T.v.length + ' × ' + T.o.ch[0] + ' × ' + T.o.ch[1] : shape(T.v); }
  function meta(T) { return '<span class="wk-ty">' + (Array.isArray(T.v) ? shp(T) + ' ' : 'scalar ') + esc(T.ty) + '</span>'; }
  function size(T) { var b = W.bytes(T.v, T.ty); return b === null ? '' : b < 1 ? Math.round(b * 8) + ' bit' + (b * 8 > 1 ? 's' : '') : (b % 1 ? b.toFixed(1) : b) + ' B'; }

  /* a tensor as a table. opts: before (mark differences), edit(i, j, value), tag, sfx (index or transpose, shown after the name), T (transposed),
     col (a vector as a column), front (channel shown in front), flip(k) */
  function origin(T) { return T.changed && T.changed.length ? 'from step ' + T.changed[T.changed.length - 1] : T.born ? 'from step ' + T.born : 'given'; }
  function tagOf(t) { return t ? ' <span class="wk-tag wk-' + (/^added|^changed/.test(t) ? t : 'from') + '">' + t + '</span>' : ''; }
  function tensor(T, opts) {
    opts = opts || {}; var name = tx(T.name + (opts.sfx || ''));
    if (!Array.isArray(T.v) && !opts.edit) { /* a scalar: name = value */
      var sb = el('div', 'wk-t wk-sc', '<b>' + name + '</b> = <span class="wk-v' + (opts.before !== undefined && opts.before !== T.v ? ' ch' : '') + '">' + tx(show(T.v, T)) + '</span>' + (opts.tag ? tagOf(opts.tag) : '')); sb.wkT = T; return sb;
    }
    var v = T.v, o = T.o || {}, box = el('div', 'wk-t'), b4 = opts.before, m = h.is2(v) ? v : Array.isArray(v) ? [v] : [[v]], vec = Array.isArray(v) && !h.is2(v), ch = o.ch && h.is2(v) ? o.ch : null, fr = ch ? Math.min(opts.front || 0, v.length - 1) : 0;
    var nums = h.flat(m).filter(function (x) { return typeof x === 'number' && isFinite(x); }), top = nums.length ? h.max(nums.map(Math.abs)) : 0, flipd = opts.T || opts.col && vec;
    box.appendChild(el('div', 'wk-cap', '<b>' + name + '</b> <span class="wk-ty">' + (ch ? v.length + ' × ' + ch[0] + ' × ' + ch[1] + ' ' : Array.isArray(v) ? (opts.T && !vec ? m[0].length + ' × ' + m.length : shape(v)) + ' ' : '') + esc(T.ty) + '</span>' + tagOf(opts.tag)));
    function td(i, j, R, C) {
      var x = m[i][j], num = typeof x === 'number' && isFinite(x), a = num && top ? Math.abs(x) / top : 0, bx = b4 === undefined ? undefined : h.is2(b4) ? (b4[i] || [])[j] : Array.isArray(b4) ? b4[j] : b4;
      var dif = b4 !== undefined && (typeof x === 'number' && typeof bx === 'number' ? Math.abs(x - bx) > 1e-9 * (1 + Math.abs(x)) : x !== bx), at = ' data-i="' + i + '" data-j="' + j + '" data-r="' + R + '" data-c="' + C + '"';
      var cls = (num ? (x < 0 ? 'neg' : 'pos') : 'str') + (dif ? ' ch' : '') + (o.hl && o.hl(i, j) ? ' hl' : '');
      if (opts.edit && num && !o.fix) return '<td class="' + cls + '" style="--m:' + a.toFixed(3) + '"><input type="text" inputmode="decimal" aria-label="' + esc(T.name.replace(/[{}_^]/g, '')) + (ch ? ' channel ' : ' row ') + (i + 1) + (ch ? ', value ' : ', column ') + (j + 1) + '"' + at + ' value="' + (isInt(T.ty) ? x : h.round(x, 4)) + '"></td>';
      return '<td class="' + cls + '"' + at + ' style="--m:' + a.toFixed(3) + '">' + tx(show(x, T)) + '</td>';
    }
    var rows = [], rl = null, cl = null, R, C;
    if (ch) for (R = 0; R < ch[0]; R++) { rows.push([]); for (C = 0; C < ch[1]; C++) rows[R].push([fr, R * ch[1] + C]); }
    else if (flipd) { for (C = 0; C < m[0].length; C++) rows.push(m.map(function (_, i) { return [i, C]; })); rl = o.c; cl = vec ? null : o.r; }
    else { rows = m.map(function (r, i) { return r.map(function (_, j) { return [i, j]; }); }); rl = o.r; cl = o.c; }
    var html = cl ? '<tr>' + (rl ? '<th></th>' : '') + cl.map(function (x) { return '<th scope="col">' + tx(x) + '</th>'; }).join('') + '</tr>' : '';
    rows.forEach(function (r, R) { html += '<tr>' + (rl ? '<th scope="row">' + tx(rl[R] === undefined ? '' : rl[R]) + '</th>' : '') + r.map(function (p, C) { return td(p[0], p[1], R, C); }).join('') + '</tr>'; });
    var tb = el('table', 'wk-grid', html), wrap = el('div', 'wk-scroll'); wrap.appendChild(tb);
    if (ch) { /* a stack of channels: the front one is shown, up to three more are seen behind it */
      var st = el('div', 'wk-stack wk-n' + Math.min(v.length, 4)), nm = function (k) { return o.r && o.r[k] ? tx(o.r[k]) : 'channel ' + (k + 1); }; st.appendChild(wrap); box.appendChild(st);
      var fl = el('div', 'wk-flip'); v.forEach(function (_, k) { var b = el('button', 'wk-fb', String(k + 1)); b.type = 'button'; b.title = nm(k).replace(/<[^>]*>/g, ''); b.setAttribute('aria-label', 'Bring ' + b.title + ' to the front'); if (k === fr) b.setAttribute('aria-current', 'true'); b.addEventListener('click', function () { opts.flip && opts.flip(k, T.name); }); fl.appendChild(b); });
      fl.appendChild(el('span', 'wk-fn', nm(fr))); box.appendChild(fl);
    } else box.appendChild(wrap);
    if (opts.edit) tb.addEventListener('change', function (e) { var t = e.target, x = parseFloat(String(t.value).replace('−', '-').replace(',', '.')); if (isFinite(x)) opts.edit(+t.getAttribute('data-i'), +t.getAttribute('data-j'), isInt(T.ty) ? Math.round(x) : x); });
    box.wkT = T; box.wkDim = !Array.isArray(v) || ch ? null : [rows.length, rows[0].length]; return box;
  }

  function draw(host, d) {
    var c = W.defaults(d), edits = {}, cur = 0, all = false, front = 0, R;
    var body = el('div', 'wk-body nomath'); body.appendChild(el('p', 'wk-task', tx(d.task)));
    var A = el('section', 'wk-plan'); A.innerHTML = '<h4 class="wk-h">The steps, before any numbers</h4>'; var list = el('ol', 'wk-list'); A.appendChild(list); body.appendChild(A);
    var B = el('section', 'wk-run'); B.innerHTML = '<div class="wk-top"><h4 class="wk-h">The same steps on numbers</h4></div>'; body.appendChild(B);
    var allB = el('button', 'wk-b wk-all', 'Show every step'); allB.type = 'button'; allB.addEventListener('click', function () { all = !all; allB.textContent = all ? 'One step at a time' : 'Show every step'; view(); }); B.firstChild.appendChild(allB);
    var ctl = el('div', 'wk-ctl'); B.appendChild(ctl);
    (d.ctl || []).forEach(function (k) {
      var l = el('label', 'wk-c', '<span>' + tx(k.label) + '</span>'), s = document.createElement('select');
      k.o.forEach(function (o, i) { var op = document.createElement('option'); op.value = i; op.innerHTML = esc(o[1]); if (o[0] === k.v) op.selected = true; s.appendChild(op); });
      s.addEventListener('change', function () { c[k.k] = k.o[+s.value][0]; if (k.data) edits = {}; redo(); }); l.appendChild(s); ctl.appendChild(l);
    });
    var reset = el('button', 'wk-b', 'Restore the numbers'); reset.type = 'button'; reset.hidden = true; reset.addEventListener('click', function () { edits = {}; redo(); }); ctl.appendChild(reset);
    var nav = el('div', 'wk-nav'); B.appendChild(nav);
    var stage = el('div', 'wk-stage'); stage.setAttribute('aria-live', 'polite'); B.appendChild(stage);
    if (d.note) body.appendChild(el('p', 'wk-note', tx(d.note)));

    function plan() {
      list.innerHTML = '';
      var li = el('li', 'wk-li wk-g', '<div class="wk-lt"><span class="wk-no">0</span><b>What you are given</b></div>'), dl = el('dl', 'wk-dl');
      R.given.forEach(function (T) { dl.appendChild(el('div', '', '<dt>' + tx(T.name) + '</dt><dd>' + tx(T.def) + ' ' + meta(T) + '</dd>')); }); li.appendChild(dl); list.appendChild(li);
      R.steps.forEach(function (s) {
        var q = el('li', 'wk-li', '<div class="wk-lt"><span class="wk-no">' + s.no + '</span><b>' + tx(s.t) + '</b></div><div class="wk-f">' + tx(s.f) + '</div>'), l = el('dl', 'wk-dl');
        s.writes.forEach(function (T) { var up = T.before !== undefined; l.appendChild(el('div', '', '<dt>' + tx(T.name) + '</dt><dd>' + tx(T.def) + ' ' + meta(T) + ' <span class="wk-tag wk-' + (up ? 'changed' : 'added') + '">' + (up ? 'changed' : 'added') + '</span></dd>')); });
        q.appendChild(l); list.appendChild(q);
      });
    }
    function navbar() {
      nav.innerHTML = ''; var N = R.steps.length;
      function b(txt, on, cls, lab) { var x = el('button', 'wk-b ' + (cls || ''), txt); x.type = 'button'; if (lab) x.setAttribute('aria-label', lab); x.addEventListener('click', on); nav.appendChild(x); return x; }
      if (!all) {
        b('← Back', function () { go(cur - 1); }, 'wk-prev').disabled = cur === 0;
        var dots = el('span', 'wk-dots'); nav.appendChild(dots);
        for (var i = 0; i <= N; i++) (function (i) { var x = el('button', 'wk-d' + (i < cur ? ' done' : ''), String(i)); x.type = 'button'; x.title = i ? R.steps[i - 1].t.replace(/[{}@]/g, '') : 'What you are given'; x.setAttribute('aria-label', 'Step ' + i + ': ' + x.title); if (i === cur) x.setAttribute('aria-current', 'step'); x.addEventListener('click', function () { go(i); }); dots.appendChild(x); })(i);
        b('Next step →', function () { go(cur + 1); }, 'wk-next').disabled = cur === N;
      }
    }
    function go(i) { cur = h.clip(i, 0, R.steps.length); var f = document.activeElement, cls = f && nav.contains(f) ? f.className : ''; view(); if (cls) { var t = nav.querySelector(/wk-d/.test(cls) ? '[aria-current]' : /wk-prev/.test(cls) ? '.wk-prev' : '.wk-next'); if (t && t.disabled) t = nav.querySelector('[aria-current]'); if (t) t.focus({ preventScroll: true }); } }

    function given() {
      var f = el('div', 'wk-step'); f.appendChild(el('div', 'wk-st', '<span class="wk-no">0</span><b>What you are given</b>'));
      var row = el('div', 'wk-row'), can = false;
      R.given.forEach(function (T) {
        var num = h.flat(T.v).some(function (x) { return typeof x === 'number'; }) && !T.o.fix; can = can || num;
        var cell = el('div', 'wk-out'); cell.appendChild(tensor(T, { edit: num ? function (i, j, x) { var v = clone(T.v); if (h.is2(v)) v[i][j] = x; else if (Array.isArray(v)) v[j] = x; else v = x; edits[T.name] = v; redo([T.name, i, j]); } : null, front: front, flip: flip })); cell.appendChild(el('p', 'wk-def', tx(T.def))); row.appendChild(cell);
      }); f.appendChild(row); if (can) f.appendChild(el('p', 'wk-hint', 'Type over any number: every step is computed again from what you enter.')); return f;
    }
    function flip(k, nm) { front = k; view(); var t = Array.prototype.filter.call(stage.querySelectorAll('.wk-t'), function (x) { return x.wkT.name === nm; })[0]; if (t && (t = t.querySelector('.wk-fb[aria-current]'))) t.focus({ preventScroll: true }); }
    function step(s) {
      var f = el('div', 'wk-step'); f.appendChild(el('div', 'wk-st', '<span class="wk-no">' + s.no + '</span><b>' + tx(s.t) + '</b>')); f.appendChild(el('div', 'wk-f', tx(s.f)));
      var cellLine = el('div', 'wk-cell'), shown = {}, made = {}, prods = []; cellLine.hidden = true;
      var wr = {}, rd = {}; s.writes.forEach(function (T) { wr[T.name] = T; }); s.reads.forEach(function (T) { rd[T.name] = T; });
      function old(T) { return { name: T.name, v: T.before, ty: T.ty, o: T.o, born: T.born, changed: T.changed.slice(0, -1) }; }
      function put(name, sfx, tr, col, out) {
        var T = s.mem[name], w = wr[name], isOut = w && (out || w.before === undefined), X = w && !isOut ? old(w) : T, key = name + (isOut ? '>' : '<'), scal = !Array.isArray(X.v);
        if (shown[key] && !scal) return el('span', 'wk-again', '<b>' + tx(name + (sfx || '') + (tr ? '^T' : '')) + '</b>');
        shown[key] = true; if (isOut && !out) shown[name + '>'] = true;
        var e = tensor(X, { sfx: (sfx || '') + (tr && !scal ? '^T' : ''), T: tr && h.is2(X.v), col: col, tag: isOut ? (w.before === undefined ? 'added' : 'changed') : origin(X), before: isOut ? w.before : undefined, front: front, flip: flip }); e.className += isOut ? ' wk-out1' : ''; if (isOut) made[name] = e; return e;
      }
      var line = null, colOut = 0;
      function pieces(ps, host, out) {
        ps.forEach(function (p, i) {
          if (p.f) { var fr = el('div', 'wk-frac'), a = el('div', 'wk-fp'), b = el('div', 'wk-fp'); pieces(p.f[0], a, out); pieces(p.f[1], b, out); fr.appendChild(a); fr.appendChild(b); host.appendChild(fr); return; }
          if (p.n) {
            var q = ps[i - 1], l2 = ps[i - 2], near = q && q.n ? q : q && q.s !== undefined && !q.s.trim() && l2 && l2.n ? l2 : null, X = s.mem[p.n], vec = X && Array.isArray(X.v) && !h.is2(X.v), A = near && s.mem[near.n], col = false;
            if (vec && A && h.is2(A.v) && !p.T) { var an = near.T ? A.v.length : A.v[0].length; col = X.v.length === an; if (col) colOut = near.T ? A.v[0].length : A.v.length; }
            if (out && vec && colOut && X.v.length === colOut) col = true;
            if (near) host.appendChild(el('span', 'wk-op', '×'));
            var e = put(p.n, p.i, p.T, col, out); if (near && host.wkLast && e.wkDim && host.wkLast.wkDim) prods.push([host.wkLast, e]); host.wkLast = e; host.appendChild(e); return;
          }
          if (p.s.trim()) host.appendChild(el('span', 'wk-op', tx(p.s.trim())));
        });
      }
      var eqs = W.parse(s.f, s.order), box = el('div', 'wk-eqs');
      eqs.forEach(function (e) {
        line = el('div', 'wk-eq'); colOut = 0; var has = function (ps, t) { return ps && ps.some(function (p) { return p.n ? t(p.n) : p.f ? has(p.f[0], t) || has(p.f[1], t) : false; }); };
        if (!has(e.r, function () { return true; }) && !has(e.l, function () { return true; })) return;
        var lw = has(e.l, function (k) { return wr[k]; });
        if (e.l && lw) { pieces(e.r, line, false); line.appendChild(el('span', 'wk-op wk-to', '=')); pieces(e.l, line, true); }
        else { if (e.l) { pieces(e.l, line, false); line.appendChild(el('span', 'wk-op', e.op)); } pieces(e.r, line, false); }
        box.appendChild(line);
      });
      var first = s.reads.filter(function (T) { return !shown[T.name + '<'] && !(wr[T.name] && wr[T.name].before === undefined); });
      s.writes.forEach(function (T) { if (T.before !== undefined && !shown[T.name + '<'] && !first.some(function (x) { return x.name === T.name; })) first.push(old(T)); });
      if (first.length) { var u = el('div', 'wk-side'); u.appendChild(el('div', 'wk-sl', box.children.length ? 'also used in this step' : 'used in this step')); first.forEach(function (T) { if (wr[T.name]) T = old(wr[T.name]); u.appendChild(tensor(T, { tag: origin(T), front: front, flip: flip })); }); f.appendChild(u); }
      f.appendChild(box);
      var rest = s.writes.filter(function (T) { return !shown[T.name + '>']; });
      if (rest.length) { var v = el('div', 'wk-side'); v.appendChild(el('div', 'wk-sl', 'result')); rest.forEach(function (T) { v.appendChild(put(T.name, '', false, false, true)); }); f.appendChild(v); }
      s.writes.forEach(function (T) {
        var t = made[T.name], fn = s.cells[T.name], tb = t && t.querySelector('table'); if (!fn || !tb) return;
        tb.className += ' is-live'; tb.tabIndex = 0; tb.setAttribute('aria-label', 'Choose a cell to see its arithmetic. Arrow keys move.');
        function pick(i, j) {
          var td = tb.querySelector('td[data-i="' + i + '"][data-j="' + j + '"]'); if (!td) return; var txt = fn[i] && fn[i][j];
          f.querySelectorAll('.on,.mm').forEach(function (x) { x.classList.remove('on', 'mm'); }); td.classList.add('on'); tb.wkAt = td;
          var used = []; prods.forEach(function (p) { var A = p[0].wkDim, B = p[1].wkDim, O = t.wkDim, r = +td.getAttribute('data-r'), k = +td.getAttribute('data-c'); if (!O || A[1] !== B[0] || A[0] !== O[0] || B[1] !== O[1]) return; used.push(p[0], p[1]); p[0].querySelectorAll('td[data-r="' + r + '"]').forEach(function (x) { x.classList.add('mm'); }); p[1].querySelectorAll('td[data-c="' + k + '"]').forEach(function (x) { x.classList.add('mm'); }); });
          f.querySelectorAll('.wk-t').forEach(function (x) {
            if (x === t || !x.wkT || used.indexOf(x) >= 0) return; var V = x.wkT.v, y = null, q = function (a, b) { return x.querySelector('td[data-i="' + a + '"][data-j="' + b + '"]'); };
            if (shape(V) === shape(T.v)) y = q(i, j); else if (h.is2(T.v) && Array.isArray(V) && !h.is2(V)) { var nr = T.v.length, nc = T.v[0].length; if (V.length === nr && (nr !== nc || T.o.ch)) y = q(0, i); else if (V.length === nc && nr !== nc) y = q(0, j); }
            else if (h.is2(T.v) && h.is2(V) && V.length === T.v.length && T.v[0].length % V[0].length === 0) y = q(i, Math.floor(j * V[0].length / T.v[0].length));
            if (y) y.classList.add('on');
          });
          cellLine.hidden = !txt; if (txt) cellLine.innerHTML = '<span class="wk-sl">the framed cell</span> ' + tx(txt);
        }
        function at(e) { var td = e.target.closest && e.target.closest('td'); if (td && tb.contains(td)) pick(+td.getAttribute('data-i'), +td.getAttribute('data-j')); }
        tb.addEventListener('click', at); tb.addEventListener('mouseover', at);
        tb.addEventListener('keydown', function (e) { var k = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key]; if (!k) return; e.preventDefault(); var p = tb.wkAt || tb.querySelector('td'), z = tb.querySelector('td[data-r="' + (+p.getAttribute('data-r') + k[0]) + '"][data-c="' + (+p.getAttribute('data-c') + k[1]) + '"]'); if (z) pick(+z.getAttribute('data-i'), +z.getAttribute('data-j')); });
        if (!f.wkPick) f.wkPick = function () { var z = tb.querySelector('td'); pick(+z.getAttribute('data-i'), +z.getAttribute('data-j')); };
      });
      f.appendChild(cellLine); if (s.say) f.appendChild(el('div', 'wk-say', tx(s.say))); if (f.wkPick) f.wkPick();
      return f;
    }
    function ledger(s) {
      var mem = s ? s.mem : {}, ord = s ? s.order : R.given.map(function (T) { mem[T.name] = T; return T.name; }), no = s ? s.no : 0, box = el('div', 'wk-led');
      box.appendChild(el('div', 'wk-sl', 'in memory after step ' + no));
      box.appendChild(el('ul', 'wk-chips', ord.map(function (k) { var T = mem[k], st = T.changed.length ? 'changed in step ' + T.changed.join(', ') : T.born ? 'added in step ' + T.born : 'given', now = T.born === no && no || T.changed.indexOf(no) >= 0; return '<li class="' + (now ? 'now' : '') + '"><b>' + tx(T.name) + '</b><span>' + (Array.isArray(T.v) ? shp(T) + ' ' + esc(T.ty) + (size(T) ? ', ' + size(T) : '') : tx(show(T.v, T))) + '</span><i>' + st + '</i></li>'; }).join('')));
      return box;
    }
    function view() {
      navbar(); stage.innerHTML = '';
      if (all) { stage.appendChild(given()); R.steps.forEach(function (s) { stage.appendChild(step(s)); }); stage.appendChild(ledger(R.steps[R.steps.length - 1])); }
      else { stage.appendChild(cur ? step(R.steps[cur - 1]) : given()); stage.appendChild(ledger(cur ? R.steps[cur - 1] : null)); }
    }
    function redo(focus) {
      try { R = W.exec(d, c, edits); } catch (e) { stage.innerHTML = ''; stage.appendChild(el('p', 'wk-hint', 'These numbers do not work here: a step divides by zero or loses its shape. Restore them to go on.')); reset.hidden = false; return; }
      reset.hidden = !Object.keys(edits).length; cur = Math.min(cur, R.steps.length); plan(); view();
      if (focus) { var i = stage.querySelectorAll('.wk-t'); i.forEach(function (x) { if (x.wkT.name === focus[0]) { var y = x.querySelector('input[data-i="' + focus[1] + '"][data-j="' + focus[2] + '"]'); if (y) y.focus({ preventScroll: true }); } }); }
    }
    redo(); host.appendChild(body);
  }

  function init(det) {
    var id = det.getAttribute('data-walk') || '', p = id.split('/'), sum = det.querySelector('summary'); if (!sum || det.wkInit) return; det.wkInit = true;
    var t = sum.innerHTML; sum.innerHTML = '<span class="wk-k">Step by step, with numbers</span><span class="wk-tt">' + t + '</span>';
    det.addEventListener('toggle', function () {
      if (!det.open || det.wkDone) return; det.wkDone = true;
      load(p[0], function (err) { var d = DEFS[p[1]]; if (err || !d) { det.wkDone = false; if (!det.querySelector('.wk-hint')) det.appendChild(el('p', 'wk-hint', 'This walkthrough could not be loaded. Reload the page to try again.')); return; } draw(det, d); });
    });
  }
  function start() { document.querySelectorAll('details.walk').forEach(init); }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
})(typeof window !== 'undefined' ? window : globalThis);
