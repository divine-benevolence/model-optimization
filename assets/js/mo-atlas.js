/* ==========================================================================
   Model Optimization — instruments
   The Table (filters, detail drawer, add-to-stack) · Stack Builder (ordering,
   clashes, redundancies, missing recovery) · compatibility matrix · Datatype Map.
   The selector (home page and Finder) is mo-finder.js, on top of window.MOAtlas.
   Data: /assets/data/techniques.json (built from _data/*.yml).
   ========================================================================== */
(function (root) {
  'use strict';
  var STAGES = ['design', 'structural', 'recovery', 'graph prep', 'transform', 'sparsify', 'quantize', 'train-aware', 'compile', 'runtime'];
  var DATA_LV = { none: 0, calib: 1, finetune: 2, train: 3 };

  // ---------------------------------------------------------- pure logic
  /** Pairwise rules beyond the per-record clashes: [a, b, kind, message]. kind: clash | redundant | order | good | info */
  var RULES = [
    ['smooth', 'quarot', 'redundant', 'SmoothQuant and rotations both flatten activation outliers; pick one transform family (rotations subsume smoothing at 4 bits).'],
    ['smooth', 'spin', 'redundant', 'Learned rotations already remove the outliers SmoothQuant migrates.'],
    ['quarot', 'spin', 'redundant', 'SpinQuant replaces QuaRot’s random rotations with learned ones — use one.'],
    ['quarot', 'flat', 'redundant', 'FlatQuant/OSTQuant generalise rotation; stacking both double-transforms the same tensors.'],
    ['adaround', 'qat', 'order', 'QAT overwrites AdaRound’s learned rounding. Use the PTQ encodings only as QAT initialisation.'],
    ['qad', 'qat', 'redundant', 'QAD is QAT with a KL-to-teacher loss; choose the objective, not both.'],
    ['lora', 'gptq', 'order', 'Merge the LoRA into the BF16 weights first, then run GPTQ on the merged model.'],
    ['qlora', 'gptq', 'order', 'QLoRA trains on an NF4 base; for serving, merge into BF16 and re-quantize (GPTQ/AWQ/FP8) — do not merge into NF4.'],
    ['qlora', 'awq', 'order', 'Merge into BF16, then AWQ the merged model.'],
    ['nm', 'sparsegpt', 'good', 'SparseGPT supports 2:4 masks directly — prune to 2:4, then quantize (SparseGPT can do both jointly).'],
    ['nm', 'wanda', 'good', 'Wanda’s per-row comparison works per 4-group for 2:4 masks.'],
    ['nm', 'gptq', 'order', 'Sparsify first, quantize second: the GPTQ update must respect the mask.'],
    ['sparsegpt', 'gptq', 'good', 'Same OBS machinery; SparseGPT can prune and quantize in one pass.'],
    ['nm', 'fp4wa', 'info', 'Blackwell sparse tensor cores accept 2:4 with FP4/FP8 — errors from both add up; validate accuracy.'],
    ['expertprune', 'gptq', 'order', 'Prune experts first; pruning does not disturb block scales, merging would require re-quantization.'],
    ['llmstruct', 'gptq', 'order', 'Prune and distil in BF16, quantize last.'],
    ['llmstruct', 'fp4wa', 'order', 'Prune and distil in BF16, quantize last.'],
    ['cle', 'bnfold', 'order', 'Fold BatchNorm before equalization — CLE works on the folded weights.'],
    ['cle', 'bc', 'good', 'The DFQ pair: equalize, then correct the bias shift.'],
    ['cle', 'adaround', 'good', 'Equalize ranges first, then learn the rounding.'],
    ['specdec', 'gptq', 'info', 'Train or fine-tune the drafter against the quantized target so acceptance does not fall.'],
    ['specdec', 'fp4wa', 'info', 'Train the drafter against the NVFP4 target; quantize the drafter too (it is memory-bound).'],
    ['earlyexit', 'specdec', 'good', 'LayerSkip-style early layers can be the drafter (self-speculation).'],
    ['kvq', 'kvevict', 'good', 'Quantize what you keep, evict what you do not — compose cleanly.'],
    ['lptrain', 'gptq', 'redundant', 'An FP4/FP8-trained checkpoint is already native low precision; PTQ adds error for nothing.'],
    ['lptrain', 'fp4wa', 'redundant', 'An NVFP4-trained model needs no FP4 PTQ.'],
    ['bitnet', 'gptq', 'clash', 'BitNet weights are already ternary; GPTQ would re-quantize a quantized model.'],
    ['arb', 'dataflow', 'good', 'Arbitrary widths are free on LUT fabrics: per-layer bit-widths set the MAC budget.'],
    ['hawq', 'dataflow', 'good', 'Hessian-guided bit allocation under a LUT budget is the dataflow recipe.'],
    ['repvgg', 'bnfold', 'good', 'Reparameterization ends with BN folding and branch summing into one 3×3.'],
    ['palett', 'magprune', 'good', 'Deep Compression order: prune → cluster → entropy-code.'],
    ['tome', 'fp4wa', 'good', 'Fewer tokens and cheaper tokens multiply.'],
    ['lrquant', 'smooth', 'good', 'SVDQuant migrates activation outliers into weights, then into the low-rank branch.'],
    ['awq', 'gptq', 'info', 'AWQ scaling followed by GPTQ rounding composes, but gains over either alone are small at 4 bits.'],
    ['mse', 'fp4wa', 'good', 'Block-scale MSE search is the cheapest NVFP4 accuracy win.'],
    ['qad', 'fp4wa', 'good', 'The 2026 NVFP4 recipe: PTQ, then QAD if the gap is more than ~1 %.'],
    ['gptaq', 'gptq', 'redundant', 'GPTAQ is GPTQ with a better target (the FP output on quantized inputs) — run one of them.'],
    ['obq', 'gptq', 'redundant', 'OBQ and GPTQ solve the same problem; GPTQ’s fixed order is much faster, OBQ’s greedy order slightly better on small layers.'],
    ['gptq', 'adaround', 'redundant', 'Both choose the final rounding. Run one per layer; the second would undo the first.'],
    ['gptq', 'bnfold', 'order', 'On CNNs, fold BatchNorm first: GPTQ must see the weights that will be deployed.'],
    ['gptq', 'bc', 'good', 'On CNNs, a bias correction after GPTQ removes what is left of the mean shift.'],
    ['gptq', 'cle', 'info', 'With per-channel weight scales CLE adds little before GPTQ; use it when the target only has per-tensor scales.'],
    ['sparsegpt', 'bnre', 'good', 'On CNNs, re-estimate BatchNorm after pruning, before folding it: free accuracy.'],
    ['depgraph', 'chanprune', 'info', 'DepGraph finds which channels must go together; the channel criterion (ℓ1, BN γ, Taylor) scores them.'],
    ['depgraph', 'gptq', 'order', 'Prune, recover, then quantize.'],
    ['qarep', 'repvgg', 'redundant', 'QARepVGG is RepVGG with quantization-safe normalisation — train that version from the start.'],
    ['repvgg', 'winograd', 'good', 'A plain stack of 3×3 stride-1 convolutions is exactly what Winograd accelerates.'],
    ['dwsep', 'winograd', 'info', 'Depthwise-separable networks spend their time in 1×1 convolutions, which Winograd cannot help.'],
    ['lsq', 'dampen', 'good', 'Learned steps make oscillation worse near the end of training; dampening or freezing fixes it.'],
    ['dampen', 'bnre', 'good', 'Both address stale BatchNorm statistics caused by flipping weights.'],
    ['stepkd', 'featcache', 'redundant', 'With 1–4 steps there is no neighbouring step left to reuse. Cache for long samplers, distil for short ones.'],
    ['stepkd', 'lrquant', 'good', 'Fewer steps and cheaper steps multiply. Distil first, then quantize the distilled model.'],
    ['patchinf', 'memplan', 'good', 'Patches lower the peak of the first stage; the arena planner then packs the rest.'],
    ['densekd', 'qat', 'good', 'Distil the detector while its student is fake-quantized.'],
    ['a2q', 'dataflow', 'good', 'Narrow accumulators save LUTs in every processing element.'],
    ['rigl', 'magprune', 'redundant', 'RigL already searches the mask during training.'],
    ['vitptq', 'smooth', 'info', 'Both fix post-LayerNorm channel ranges; RepQ-ViT also handles the post-softmax tail.']
  ];

  function byId(cat) { var m = {}; cat.techniques.forEach(function (t) { m[t.id] = t; }); return m; }

  /** Analyse a stack (array of ids). Returns {ordered, notes:[{kind,msg}]}. */
  function analyseStack(ids, cat) {
    var M = byId(cat), sel = ids.filter(function (i) { return M[i]; });
    var ordered = sel.slice().sort(function (a, b) { return M[a].stage - M[b].stage || sel.indexOf(a) - sel.indexOf(b); });
    var notes = [], has = function (i) { return sel.indexOf(i) !== -1; }, seen = {};
    sel.forEach(function (a) { (M[a].clashes_with || []).forEach(function (b) { var k = [a, b].sort().join('|'); if (has(b) && !seen[k]) { seen[k] = 1; notes.push({ kind: 'clash', msg: M[a].name + ' clashes with ' + M[b].name + '.' }); } }); });
    RULES.forEach(function (r) { if (has(r[0]) && has(r[1])) { var k = [r[0], r[1]].sort().join('|'); if (seen[k] && r[2] === 'clash') return; seen[k] = 1; notes.push({ kind: r[2], msg: r[3] }); } });
    var stages = sel.map(function (i) { return M[i].stage; });
    var structural = sel.filter(function (i) { return M[i].stage === 1 && i !== 'expertprune' && i !== 'svd'; });
    if (structural.length && !sel.some(function (i) { return M[i].stage === 2 || i === 'qad'; })) notes.push({ kind: 'clash', msg: 'Structural pruning without a recovery step (KD, LoRA) usually loses most of its benefit — add distillation.' });
    if (sel.some(function (i) { return M[i].family === 'wa'; }) && !sel.some(function (i) { return ['gptq', 'awq', 'mse', 'fp4wa', 'autoround', 'minmax', 'pct', 'kl', 'qat', 'qad'].indexOf(i) !== -1; }) && !has('kvq')) notes.push({ kind: 'info', msg: 'A transform (smoothing/rotation) only prepares tensors — add the quantizer itself (GPTQ for weights, a calibrator for activations).' });
    if (has('cle') && !has('bnfold')) notes.push({ kind: 'info', msg: 'For CNNs, add BatchNorm folding before CLE.' });
    if (stages.indexOf(7) !== -1 && stages.indexOf(6) === -1) notes.push({ kind: 'info', msg: 'Initialise QAT/QAD from a PTQ result (calibrated scales) — it converges faster and more stably.' });
    if (!notes.length && sel.length > 1) notes.push({ kind: 'ok', msg: 'No known clashes. Order shown is the recommended application order.' });
    return { ordered: ordered, notes: notes };
  }

  /** Rank techniques for a situation q = {model, target, goals:[], data, tol}. */
  function rank(q, cat) {
    var have = DATA_LV[q.data] == null ? 1 : DATA_LV[q.data], tolW = { strict: 1.6, normal: 0.8, loose: 0.25 }[q.tol || 'normal'];
    var out = [], stretch = [];
    cat.techniques.forEach(function (t) {
      var mOk = t.models.indexOf('any') !== -1 || t.models.indexOf(q.model) !== -1;
      var tOk = t.targets.indexOf('any') !== -1 || t.targets.indexOf(q.target) !== -1;
      if (!mOk || !tOk) return;
      var g = 0; (q.goals || []).forEach(function (x) { if (t.goals.indexOf(x) !== -1) g++; });
      if ((q.goals || []).length && g === 0) return;
      var specific = t.targets.indexOf(q.target) !== -1 && t.targets.length <= 2 ? 1.5 : 0;     // built for this hardware
      var s = 3 * (t.models.indexOf(q.model) !== -1 ? 1 : 0.6) + 3 * (t.targets.indexOf(q.target) !== -1 ? 1 : 0.6) + specific + 2.2 * g + 0.6 * t.maturity - tolW * t.risk - 0.35 * t.cost;
      var why = [t.targets.indexOf(q.target) !== -1 ? q.target : 'any target', 'needs ' + t.needs, STAGES[t.stage]];
      var rec = { t: t, score: s, why: why.join(' · ') };
      if (DATA_LV[t.needs] > have) stretch.push(rec); else out.push(rec);
    });
    out.sort(function (a, b) { return b.score - a.score; }); stretch.sort(function (a, b) { return b.score - a.score; });
    return { top: out, stretch: stretch };
  }
  function matchRecipes(q, cat) {
    var res = [];
    (cat.recipes || []).forEach(function (r) {
      var m = r.match || {}, keys = Object.keys(m), ok = true, n = 0;
      keys.forEach(function (k) {
        var v = k === 'goal' ? (q.goals || []) : [q[k]];
        if (v.some(function (x) { return m[k].indexOf(x) !== -1; })) n++; else ok = false;
      });
      if (ok && keys.length) res.push({ r: r, n: n });
    });
    res.sort(function (a, b) { return b.n - a.n; });
    return res.map(function (x) { return x.r; });
  }
  var TARGET_NOTES = {
    hopper: ['Hopper has FP8 tensor cores but no FP4/INT4 math: 4-bit weights save memory (W4A16/W4A8) but W4A4 gives no speed-up.', 'FP8 W8A8 with per-token dynamic activation scales is the near-lossless default.'],
    blackwell: ['Prefer NVFP4 over MXFP4 for accuracy (finer, FP8-valued block scale); keep attention BMMs and lm_head in FP8/BF16 at first.', 'Rotations add less on NVFP4 than on INT4 — measure before adding them.'],
    gpu: ['At batch 1, decode is memory-bound: weight-only INT4 (W4A16) gives most of the speed; activation quantization rarely helps latency.'],
    cpu: ['Use INT8 VNNI/AMX for W8A8 prefill; decode wants low-bit weights (GGUF k-quants) and is memory-bandwidth bound.'],
    mobile: ['Check whether the NPU supports per-channel weights and asymmetric activations — many only do per-tensor symmetric INT8 well; CLE exists for exactly that case.', 'Unsupported ops fall back to the CPU: one fallback can cost more than all the quantization saves.'],
    mcu: ['Integer-only, per-tensor activations, peak SRAM is the binding constraint — memory planning matters as much as bits.'],
    fpga: ['Any bit-width is native on LUTs; mixed 2–6-bit per layer is normal. Balance pipeline stages (folding), keep weights on chip.'],
    asic: ['Match the formats the silicon actually has; simulate them bit-exactly (QDQ) before tape-out or deployment.']
  };

  var Pure = { analyseStack: analyseStack, rank: rank, matchRecipes: matchRecipes, RULES: RULES, STAGES: STAGES, byId: byId, TARGET_NOTES: TARGET_NOTES, DATA_LV: DATA_LV };
  if (typeof module !== 'undefined' && module.exports) { module.exports = Pure; return; }

  // ---------------------------------------------------------------- DOM
  var doc = root.document, MO = root.MO || { base: '' }, catP = null;
  function cat() { if (!catP) catP = fetch(MO.base + '/assets/data/techniques.json').then(function (r) { return r.json(); }); return catP; }
  function store(k, d) { try { var v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch (e) { return d; } }
  function save(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} }
  function h(s) { return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function lvl(v, risk) { var s = '<span class="lvl' + (risk ? ' risk' : '') + '" aria-hidden="true">'; for (var i = 0; i < 4; i++) s += '<i' + (i <= v ? ' class="on"' : '') + '></i>'; return s + '</span>'; }
  var NEEDS = { none: 'No data', calib: 'Calibration set', finetune: 'Fine-tuning data & GPUs', train: 'A training run' };
  var COST = ['seconds–minutes', 'minutes–hours on one GPU', 'GPU-days', 'pre-training scale'], RISK = ['negligible', 'low', 'moderate', 'high'], MAT = { 1: 'research', 2: 'emerging', 3: 'production' };
  function link(t) { return MO.base + '/' + t.chapter_url.split('/').pop(); }
  function specHTML(t, M, fams) {
    var fam = fams[t.family] || {};
    var chips = function (ids) { return ids.map(function (i) { var o = M[i]; return o ? '<a class="chip" href="' + link(o) + '">' + h(o.name) + '</a>' : ''; }).join(''); };
    return '<div class="spec"><div class="spec-head"><span class="spec-tile ' + (fam.b || '') + '"><span>' + t.n + '</span><b>' + h(t.symbol) + '</b></span><span class="spec-name"><b>' + h(t.name) + '</b><span>' + h(fam.name || t.family) + ' · ' + t.year + '</span></span><span class="spec-mat m' + t.maturity + '">' + MAT[t.maturity] + '</span></div>' +
      '<p class="spec-what">' + h(t.what) + '</p><dl class="spec-grid">' +
      '<div><dt>needs</dt><dd>' + NEEDS[t.needs] + '</dd></div><div><dt>cost</dt><dd>' + lvl(t.cost) + COST[t.cost] + '</dd></div>' +
      '<div><dt>buys</dt><dd>' + h(t.gain) + '</dd></div><div><dt>risk</dt><dd>' + lvl(t.risk, true) + RISK[t.risk] + ' accuracy risk</dd></div>' +
      '<div class="full spec-dt"><dt>datatype</dt><dd><b class="dtp">' + h(t.designed_for) + '</b>' + (t.also_used_with ? '<span class="dta">Also: ' + h(t.also_used_with) + '.</span>' : '') + '</dd></div>' +
      (t.graph_after ? '<div class="full spec-x"><dt>graph after</dt><dd>' + h(t.graph_after).replace(/^([^:.,]{3,40}[:.,])/, '<strong>$1</strong>') + '</dd></div>' : '') +
      '<div class="full"><dt>pays off on</dt><dd>' + h(t.pays_off_on) + '</dd></div>' +
      '<div class="full"><dt>stacks with</dt><dd>' + chips(t.stacks_with) + '</dd></div>' +
      (t.clashes_with.length ? '<div class="full"><dt>clashes with</dt><dd>' + chips(t.clashes_with) + '</dd></div>' : '') +
      (t.cross_over ? '<div class="full spec-x"><dt>crosses over</dt><dd>' + h(t.cross_over).replace(/^([^:.]{3,40}[:.])/, '<strong>$1</strong>') + '</dd></div>' : '') +
      '<div class="full"><dt>tools</dt><dd>' + h(t.tools.join(' · ')) + '</dd></div></dl>' +
      '<div class="pt-actions"><a class="btn primary" href="' + link(t) + '">Read the section →</a><button class="btn" type="button" data-add="' + t.id + '"></button><a class="btn" href="' + h(t.source_url) + '" rel="noopener">Source: ' + h(t.source) + ' ↗</a></div></div>';
  }
  function stackIds() { return store('mo-stack', []); }
  function setStack(ids) { save('mo-stack', ids); doc.dispatchEvent(new CustomEvent('mo:stack', { detail: ids })); }
  function paintAddButtons() { var s = stackIds(); Array.prototype.forEach.call(doc.querySelectorAll('[data-add]'), function (b) { var on = s.indexOf(b.getAttribute('data-add')) !== -1; b.textContent = on ? '✓ in your stack — remove' : '+ Add to stack builder'; }); Array.prototype.forEach.call(doc.querySelectorAll('.el[data-id]'), function (e) { e.classList.toggle('instack', s.indexOf(e.getAttribute('data-id')) !== -1); }); }
  doc.addEventListener('click', function (e) {
    var b = e.target.closest && e.target.closest('[data-add]'); if (!b) return;
    var id = b.getAttribute('data-add'), s = stackIds(), i = s.indexOf(id);
    if (i === -1) s.push(id); else s.splice(i, 1); setStack(s); paintAddButtons();
  });
  doc.addEventListener('mo:stack', paintAddButtons);

  // ------------------------------------------------------------- the Table
  function initTable() {
    var table = doc.getElementById('ptable'), detail = doc.getElementById('ptDetail'), tools = doc.getElementById('ptTools');
    if (!table) return;
    paintAddButtons();
    if (!detail) return; // home page: tiles are plain links
    cat().then(function (C) {
      var M = byId(C), fams = {}; C.families.forEach(function (f) { fams[f.id] = f; });
      function show(id, scroll) {
        var t = M[id]; if (!t) return;
        Array.prototype.forEach.call(table.querySelectorAll('.el'), function (e) { e.classList.toggle('sel', e.getAttribute('data-id') === id); });
        detail.innerHTML = specHTML(t, M, fams); if (window.MOMath) window.MOMath.scripts(detail); paintAddButtons();
        if (history.replaceState) history.replaceState(null, '', '#' + id);
        if (scroll) detail.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
      table.addEventListener('click', function (e) { var a = e.target.closest('.el[data-id]'); if (!a) return; e.preventDefault(); show(a.getAttribute('data-id'), true); });
      var hid = (location.hash || '').slice(1); show(M[hid] ? hid : 'gptq', !!M[hid]);
      if (tools) {
        var f = { q: '', pills: {} };
        function apply() {
          var n = 0;
          Array.prototype.forEach.call(table.querySelectorAll('.el[data-id]'), function (e) {
            var t = M[e.getAttribute('data-id')], ok = true;
            Object.keys(f.pills).forEach(function (k) {
              if (!f.pills[k]) return; var p = k.split(':');
              if (p[0] === 'needs') ok = ok && DATA_LV[t.needs] <= DATA_LV[p[1]];
              if (p[0] === 'model') ok = ok && (t.models.indexOf(p[1]) !== -1 || t.models.indexOf('any') !== -1);
              if (p[0] === 'target') ok = ok && (t.targets.indexOf(p[1]) !== -1 || t.targets.indexOf('any') !== -1);
              if (p[0] === 'dt') ok = ok && t.datatypes.indexOf(p[1]) !== -1;
              if (p[0] === 'cross') ok = ok && !!t.cross_over;
              if (p[0] === 'mat') ok = ok && t.maturity >= +p[1];
              if (p[0] === 'risk') ok = ok && t.risk <= +p[1];
            });
            if (f.q) { var hay = (t.name + ' ' + t.what + ' ' + t.id + ' ' + t.tools.join(' ') + ' ' + t.source + ' ' + t.designed_for).toLowerCase(); ok = ok && f.q.split(/\s+/).every(function (w) { return hay.indexOf(w) !== -1; }); }
            e.classList.toggle('dim', !ok); if (ok) n++;
          });
          var c = doc.getElementById('ptCount'); if (c) c.textContent = n + ' of ' + C.techniques.length + ' shown';
        }
        tools.addEventListener('click', function (e) { var b = e.target.closest('.pill'); if (!b) return; var k = b.getAttribute('data-f'), on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', String(on)); f.pills[k] = on; apply(); });
        var inp = tools.querySelector('input[type="search"]'); if (inp) inp.addEventListener('input', function () { f.q = inp.value.trim().toLowerCase(); apply(); });
        apply();
      }
    });
  }

  // -------------------------------------------------------- stack builder
  function initBuilder() {
    var box = doc.getElementById('builder'); if (!box) return;
    cat().then(function (C) {
      var M = byId(C), pool = doc.createElement('div'), out = doc.createElement('div');
      pool.className = 'pool'; out.className = 'out'; box.appendChild(pool); box.appendChild(out);
      var groups = {}; C.techniques.forEach(function (t) { (groups[t.stage] = groups[t.stage] || []).push(t); });
      Object.keys(groups).sort(function (a, b) { return a - b; }).forEach(function (s) {
        var hd = doc.createElement('div'); hd.className = 'pool-h'; hd.textContent = s + ' · ' + STAGES[s]; pool.appendChild(hd);
        groups[s].forEach(function (t) { var b = doc.createElement('button'); b.type = 'button'; b.className = 'opt'; b.setAttribute('data-t', t.id); b.textContent = t.name; pool.appendChild(b); });
      });
      function render() {
        var ids = stackIds(), a = analyseStack(ids, C);
        Array.prototype.forEach.call(pool.querySelectorAll('.opt'), function (b) { b.setAttribute('aria-pressed', String(ids.indexOf(b.getAttribute('data-t')) !== -1)); });
        var html = '<div class="recipe-head"><b>Your stack</b><span>' + a.ordered.length + ' techniques · sorted into application order</span></div>';
        if (!a.ordered.length) html += '<p class="lab-note">Pick techniques on the left (or press “Add to stack builder” on any spec card in the Table). The builder orders them by pipeline stage and checks known clashes, redundancies and missing steps.</p>';
        else {
          html += '<ol class="stage-list">' + a.ordered.map(function (id, i) { var t = M[id]; return '<li><span class="sn">' + (i + 1) + '</span><span><b><a href="' + link(t) + '">' + h(t.name) + '</a></b><br><span class="sg">' + t.stage + ' · ' + STAGES[t.stage] + ' · needs ' + t.needs + '</span></span><button type="button" aria-label="Remove ' + h(t.name) + '" data-rm="' + id + '">×</button></li>'; }).join('') + '</ol>';
          html += '<ul class="warnlist">' + a.notes.map(function (n) { return '<li class="' + (n.kind === 'good' || n.kind === 'ok' ? 'ok' : n.kind === 'info' || n.kind === 'order' ? 'info' : '') + '"><b>' + ({ clash: 'Clash', redundant: 'Redundant', order: 'Order', good: 'Works well', info: 'Note', ok: 'OK' })[n.kind] + ':</b> ' + h(n.msg) + '</li>'; }).join('') + '</ul>';
          html += '<div class="pt-actions"><button class="btn" type="button" id="stackCopy">Copy plan as text</button><button class="btn" type="button" id="stackClear">Clear</button></div>';
        }
        out.innerHTML = html;
        var cp = doc.getElementById('stackCopy'); if (cp) cp.addEventListener('click', function () { var txt = a.ordered.map(function (id, i) { return (i + 1) + '. ' + M[id].name + ' [' + STAGES[M[id].stage] + ']'; }).join('\n') + '\n' + a.notes.map(function (n) { return '- ' + n.kind + ': ' + n.msg; }).join('\n'); if (navigator.clipboard) navigator.clipboard.writeText(txt); cp.textContent = 'Copied'; });
        var cl = doc.getElementById('stackClear'); if (cl) cl.addEventListener('click', function () { setStack([]); });
      }
      pool.addEventListener('click', function (e) { var b = e.target.closest('.opt'); if (!b) return; var id = b.getAttribute('data-t'), s = stackIds(), i = s.indexOf(id); if (i === -1) s.push(id); else s.splice(i, 1); setStack(s); });
      out.addEventListener('click', function (e) { var b = e.target.closest('[data-rm]'); if (!b) return; var s = stackIds(), i = s.indexOf(b.getAttribute('data-rm')); if (i !== -1) s.splice(i, 1); setStack(s); });
      doc.addEventListener('mo:stack', render); render();
    });
  }

  // ------------------------------------------------------ compatibility
  function initMatrix() {
    var box = doc.getElementById('compat'); if (!box) return;
    var ids = (box.getAttribute('data-ids') || '').split(',').filter(Boolean);
    cat().then(function (C) {
      var M = byId(C); ids = ids.filter(function (i) { return M[i]; });
      function rel(a, b) {
        if (a === b) return null;
        var k = null;
        RULES.forEach(function (r) { if ((r[0] === a && r[1] === b) || (r[0] === b && r[1] === a)) k = { kind: r[2], msg: r[3] }; });
        if (!k && ((M[a].clashes_with || []).indexOf(b) !== -1 || (M[b].clashes_with || []).indexOf(a) !== -1)) k = { kind: 'clash', msg: M[a].name + ' and ' + M[b].name + ' clash (see their spec cards).' };
        if (!k && ((M[a].stacks_with || []).indexOf(b) !== -1 || (M[b].stacks_with || []).indexOf(a) !== -1)) k = { kind: 'good', msg: M[a].name + ' stacks with ' + M[b].name + '.' };
        return k;
      }
      var SYM = { good: '●', info: '●', order: '→', redundant: '≈', clash: '✕' };
      var html = '<div class="compat-wrap"><table class="compat"><thead><tr><th></th>' + ids.map(function (i) { return '<th scope="col"><span>' + h(M[i].symbol) + '</span></th>'; }).join('') + '</tr></thead><tbody>';
      ids.forEach(function (a) {
        html += '<tr><th scope="row"><a href="' + link(M[a]) + '">' + h(M[a].symbol) + '</a><span>' + h(M[a].name) + '</span></th>';
        ids.forEach(function (b) {
          var r = rel(a, b);
          if (a === b) html += '<td class="cx-self"></td>';
          else if (!r) html += '<td></td>';
          else html += '<td class="cx-' + r.kind + '" title="' + h(M[a].name + ' × ' + M[b].name + ': ' + r.msg) + '">' + SYM[r.kind] + '</td>';
        });
        html += '</tr>';
      });
      html += '</tbody></table></div><div class="compat-key"><span class="cx-good">● composes</span><span class="cx-order">→ order-sensitive</span><span class="cx-redundant">≈ redundant</span><span class="cx-clash">✕ clash</span></div><p class="lab-note" id="compatNote">Hover or tap a cell for the reason.</p>';
      box.innerHTML = html;
      var note = doc.getElementById('compatNote');
      box.addEventListener('click', function (e) { var td = e.target.closest('td[title]'); if (td && note) note.textContent = td.getAttribute('title'); });
    });
  }

  // ------------------------------------------------------ the Datatype Map
  function initDtmap() {
    var box = doc.getElementById('dtmap'); if (!box) return;
    var COLS = [['w8a8', 'W8A8', 'INT8 both'], ['fp8', 'FP8', 'E4M3'], ['w4a16', 'W4A16', 'weights only'], ['w4a8', 'W4A8', 'mixed'], ['w4a4', 'W4A4', 'INT4 both'], ['fp4', 'FP4', 'NVFP4 · MXFP4'], ['w3', '≤ W3', '3 bits or fewer'], ['w1', 'W1', 'binary · ternary']];
    cat().then(function (C) {
      var fams = {}; C.families.forEach(function (f) { fams[f.id] = f; });
      var st = { model: 'all', col: '' };
      function lead(t) { // which tags belong to “designed for”
        var d = t.designed_for, on = {}, m, re = /W(\d+(?:\.\d+)?)(?:–W?(\d+))?(?:\s*A(\d+)(?:–A?(\d+))?)?/g;
        if (/FP8/.test(d)) on.fp8 = 1; if (/NVFP4|FP4/.test(d)) on.fp4 = 1; if (/INT8/.test(d)) on.w8a8 = 1; if (/NF4/.test(d)) on.w4a16 = 1; if (/INT[123]\b/.test(d)) on.w3 = 1;
        while ((m = re.exec(d))) {
          var lo = +m[1], hi = m[2] ? +m[2] : lo, a = m[3] ? +m[3] : 16, a2 = m[4] ? +m[4] : a; if (lo > hi) { var x = lo; lo = hi; hi = x; }
          if (lo < 2) on.w1 = 1; if (hi >= 2 && lo <= 3) on.w3 = 1; if (hi >= 8 && a <= 8) on.w8a8 = 1;
          if (lo <= 4 && hi >= 4) { if (a >= 16) on.w4a16 = 1; if (Math.max(a, a2) >= 6 && a <= 8) on.w4a8 = 1; if (a <= 5) on.w4a4 = 1; }
        }
        return on;
      }
      function draw() {
        var L = C.techniques.filter(function (t) { return t.datatypes.indexOf('any') === -1 && (st.model === 'all' || t.models.indexOf(st.model) !== -1 || t.models.indexOf('any') !== -1) && (!st.col || t.datatypes.indexOf(st.col) !== -1); });
        var fam = '', html = '<div class="dtm-tools" role="group" aria-label="Model type">' + [['all', 'All models'], ['cnn', 'CNN'], ['vit', 'ViT'], ['llm', 'LLM'], ['diff', 'Diffusion']].map(function (m) { return '<button type="button" class="pill" data-m="' + m[0] + '" aria-pressed="' + (st.model === m[0]) + '">' + m[1] + '</button>'; }).join('') + '<span class="lab-note">' + L.length + ' techniques' + (st.col ? ' for this datatype' : ' tied to a datatype') + '</span></div>';
        html += '<div class="compat-wrap"><table class="dtm"><thead><tr><th scope="col">Technique</th>' + COLS.map(function (c) { return '<th scope="col"><button type="button" data-c="' + c[0] + '" aria-pressed="' + (st.col === c[0]) + '"><b>' + c[1] + '</b><small>' + c[2] + '</small></button></th>'; }).join('') + '</tr></thead><tbody>';
        L.forEach(function (t) {
          if (t.family !== fam) { fam = t.family; html += '<tr class="dtm-f ' + fams[fam].b + '"><th colspan="' + (COLS.length + 1) + '" scope="colgroup">' + h(fams[fam].name) + '</th></tr>'; }
          var on = lead(t);
          html += '<tr class="' + fams[fam].b + '"><th scope="row"><a href="' + link(t) + '">' + h(t.name) + '</a></th>' + COLS.map(function (c) { var has = t.datatypes.indexOf(c[0]) !== -1, k = has ? (on[c[0]] ? 'des' : 'use') : ''; return '<td' + (k ? ' class="' + k + '" title="' + h(t.name + ' · ' + c[1] + ': ' + (k === 'des' ? 'designed for (' + t.designed_for + ')' : 'also used (' + t.also_used_with + ')')) + '"' : '') + '>' + (k === 'des' ? '●' : k === 'use' ? '○' : '') + '</td>'; }).join('') + '</tr>';
        });
        box.innerHTML = html + '</tbody></table></div><div class="compat-key"><span>● designed for</span><span>○ also used with</span><span>click a column to keep only its techniques</span></div>';
      }
      box.addEventListener('click', function (e) { var m = e.target.closest('[data-m]'), c = e.target.closest('[data-c]'); if (m) st.model = m.getAttribute('data-m'); else if (c) st.col = st.col === c.getAttribute('data-c') ? '' : c.getAttribute('data-c'); else return; draw(); });
      draw();
    });
  }

  root.MOAtlas = { pure: Pure, cat: cat, h: h, lvl: lvl, link: link, store: store, save: save, setStack: setStack, NEEDS: NEEDS };
  function init() { initTable(); initBuilder(); initMatrix(); initDtmap(); }
  if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', init); else init();
})(typeof window !== 'undefined' ? window : this);
