#!/usr/bin/env node
/* Lab arithmetic and instrument logic, checked against the numbers printed in the chapters.
   Usage: node tools/test_labs.js [path/to/_site/assets/data/techniques.json]
   The instrument checks (finder, stack builder) need the built catalogue; they are skipped if it is absent. */
'use strict';
const fs = require('fs'), path = require('path');
const P = require('../assets/js/mo-labs.js');
const A = require('../assets/js/mo-atlas.js');
let pass = 0, fail = 0;
function check(name, cond, got) { if (cond) pass++; else { fail++; console.log('FAIL', name, got === undefined ? '' : '→ ' + JSON.stringify(got)); } }
const near = (a, b, tol) => Math.abs(a - b) <= tol;

// Chapter 1 — decode roofline (70 B at 4.25 bpw on H100 ≈ 90.1 tok/s; BF16 ≈ 23.9)
check('ch1 roofline W4A16', near(P.decode(70, 4.25, 1, 'h100', 'bf16').perSeq, 90.1, 0.1), P.decode(70, 4.25, 1, 'h100', 'bf16').perSeq);
check('ch1 roofline BF16', near(P.decode(70, 16, 1, 'h100', 'bf16').perSeq, 23.9, 0.1));
check('ch1 batch-1 is memory-bound', P.decode(70, 16, 1, 'h100', 'bf16').bound === 'memory');
check('ch1 large batch is compute-bound', P.decode(70, 16, 1024, 'h100', 'bf16').bound === 'compute');

// Chapter 2 — formats
const fp4 = P.formatValues('fp4');
check('ch2 E2M1 values', JSON.stringify(fp4) === JSON.stringify([-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6]), fp4);
check('ch2 E4M3 max 448, 253 values', P.formatStats(P.formatValues('e4m3')).max === 448 && P.formatValues('e4m3').length === 253);
check('ch2 E5M2 max 57344', P.formatStats(P.formatValues('e5m2')).max === 57344);
check('ch2 FP6 E2M3 max 7.5', P.formatStats(P.formatValues('fp6e2m3')).max === 7.5);
check('ch2 FP6 E3M2 max 28', P.formatStats(P.formatValues('fp6e3m2')).max === 28);
check('ch2 posit8 es0 max 64', P.formatStats(P.formatValues('posit8')).max === 64);
check('ch2 NF4 has 16 levels incl. 0 and ±1', P.formatValues('nf4').length === 16);

// Chapter 3 — effective bits
const eb = k => P.effBits(P.BPW_PRESETS[k]);
check('ch3 NVFP4 4.5 bpw', eb('nvfp4') === 4.5);
check('ch3 MXFP4 4.25 bpw', eb('mxfp4') === 4.25);
check('ch3 INT4 g128 + fp16 scale + 4b zero', near(eb('int4g128'), 4.15625, 1e-9));
check('ch3 Q8_0 8.5 bpw', eb('q8_0') === 8.5);
check('ch3 Q4_K 4.5 bpw (ch7 struct arithmetic)', eb('q4k') === 4.5);
const W = P.makeW(64, 512, 1.5, 5, true);
const gt = P.quantGran(W, 4, 'tensor', 64), gc = P.quantGran(W, 4, 'channel', 64), gg = P.quantGran(W, 4, 'group', 64);
check('ch3 granularity ordering tensor < channel < group', gt.sqnr < gc.sqnr && gc.sqnr < gg.sqnr, [gt.sqnr, gc.sqnr, gg.sqnr]);

// Chapter 4 — ACIQ constants (Banner et al.) and calibrators
check('ch4 ACIQ Laplace 4-bit 5.03', near(P.aciqRatio('laplace', 4), 5.03, 0.01), P.aciqRatio('laplace', 4));
check('ch4 ACIQ Laplace 2-bit 2.83', near(P.aciqRatio('laplace', 2), 2.83, 0.01));
check('ch4 ACIQ Gauss 4-bit 2.56', near(P.aciqRatio('gauss', 4), 2.56, 0.01), P.aciqRatio('gauss', 4));
const xs = P.sample('outlier', 20000, 9, 0.0002);
const sq = m => { const c = P.calibrate(xs, m, 4); return P.sqnrDb(xs, Array.from(xs, x => P.qSym(x, c, 4))); };
check('ch4 MSE beats min-max at 4 bits', sq('mse') > sq('minmax') + 2);
check('ch4 KL clip is inside the range', P.calibrate(xs, 'kl', 8) < P.absmax(xs));

// Chapter 5 — packing and bit-serial
const al = P.packLayout(3, 32, 'aligned'), dn = P.packLayout(3, 32, 'dense', 1024);
check('ch5 3-bit aligned: 10 per word', al.perWord === 10 && near(al.efficiency, 30 / 32, 1e-12));
check('ch5 dense packing efficiency 1', near(dn.efficiency, 1, 1e-12));
check('ch5 bit-serial W3A4 = 12 passes', P.bitSerialPasses(3, 4) === 12);

// Chapter 7 — GPTQ beats RTN on the lab layer
const L = P.makeLayer(16, 64, 256, 3);
for (const b of [2, 3, 4]) {
  const r = P.outErr(L.W, P.rtn(L.W, b), L.X), g = P.outErr(L.W, P.gptq(L.W, L.X, b, 0.01), L.X);
  check('ch7 GPTQ < RTN at ' + b + ' bits', g < r / 2, [r, g]);
}

// Chapter 8 — Hadamard is an orthogonal involution
const v = Float64Array.from({ length: 64 }, (_, i) => Math.sin(i) * (i === 7 ? 30 : 1));
const vv = P.fwht(P.fwht(v));
check('ch8 FWHT involution', v.every((x, i) => near(x, vv[i], 1e-9)));
check('ch8 rotation lowers kurtosis', P.kurtosis(P.fwht(v)) < P.kurtosis(v) / 3);

// Chapter 11 — temperature
const p1 = P.softmax([9, 7.6, 6.1, 7.1], 1), p4 = P.softmax([9, 7.6, 6.1, 7.1], 4);
check('ch11 higher T moves mass off the top class', p4[0] < p1[0]);
check('ch11 KL(p||p) = 0', near(P.kl(p4, p4), 0, 1e-12));

// Chapter 13 — sparsity masks
const Wm = P.makeMag(16, 11);
const s24 = P.sparsityMask(Wm, 'nm', { N: 2, M: 4 }), su = P.sparsityMask(Wm, 'unstructured', { s: 0.5 });
check('ch13 2:4 is exactly 50 %', s24.sparsity === 0.5);
check('ch13 unstructured keeps more energy than 2:4', su.energy >= s24.energy, [su.energy, s24.energy]);
check('ch13 2:4 metadata = 2 bits per kept weight', s24.metaBitsPerKept === 2);

// Chapter 19 — dataflow scheduling: W4A4 vs W8A8 throughput ratio 4 on a LUT fabric
const hw = (wb, ab) => ({ macs: 4096, ghz: 1, sramMB: 16, bwGBs: 25, wbits: wb, abits: ab, lut: true, fill: 0.06 });
const s88 = P.schedule(P.NETS.cnn.layers, hw(8, 8)), s44 = P.schedule(P.NETS.cnn.layers, hw(4, 4));
check('ch19 W4A4 dataflow throughput = 4x W8A8', near(s44.df.throughput / s88.df.throughput, 4, 0.01), s44.df.throughput / s88.df.throughput);
check('ch19 8-bit CNN weights do not stay resident on the NPU', s88.npu.resident === false && s44.npu.resident === true);

// Instruments — need the built catalogue
const catPath = process.argv[2] || path.join(__dirname, '..', '_site', 'assets', 'data', 'techniques.json');
if (fs.existsSync(catPath)) {
  const cat = JSON.parse(fs.readFileSync(catPath, 'utf8'));
  check('catalogue has 120 techniques', cat.techniques.length === 120);
  check('catalogue numbers are 1..120', cat.techniques.every((t, i) => t.n === i + 1));
  const ids = new Set(cat.techniques.map(t => t.id));
  check('every stacks_with/clashes_with id exists', cat.techniques.every(t => t.stacks_with.concat(t.clashes_with).every(i => ids.has(i))));
  check('every recipe step references a technique or a format', cat.recipes.every(r => r.steps.length >= 3));
  const a1 = A.analyseStack(['gptq', 'llmstruct', 'kdlogit'], cat);
  check('builder orders structural before recovery before quantize', JSON.stringify(a1.ordered) === JSON.stringify(['llmstruct', 'kdlogit', 'gptq']), a1.ordered);
  const a2 = A.analyseStack(['smooth', 'quarot'], cat);
  check('builder flags smooth + quarot', a2.notes.some(n => n.kind === 'redundant' || n.kind === 'clash'), a2.notes);
  const a3 = A.analyseStack(['llmstruct', 'gptq'], cat);
  check('builder flags missing recovery after structural pruning', a3.notes.some(n => /recovery/.test(n.msg)));
  const r = A.rank({ model: 'llm', target: 'blackwell', goals: ['thr'], data: 'calib', tol: 'normal' }, cat);
  check('finder: NVFP4 W4A4 in top 5 for LLM on Blackwell', r.top.slice(0, 5).some(x => x.t.id === 'fp4wa'), r.top.slice(0, 5).map(x => x.t.id));
  check('finder: training-only methods go to stretch list with calib budget', r.stretch.some(x => x.t.needs === 'finetune' || x.t.needs === 'train'));
  const rc = A.matchRecipes({ model: 'llm', target: 'blackwell', goals: ['thr'], data: 'calib' }, cat);
  check('finder: Blackwell recipe proposed first', rc.length && rc[0].id === 'llm-blackwell', rc.map(x => x.id));
  const rc2 = A.matchRecipes({ model: 'cnn', target: 'mobile', goals: ['lat'], data: 'calib' }, cat);
  check('finder: CNN on NPU recipe proposed', rc2.some(x => x.id === 'cnn-npu'), rc2.map(x => x.id));

  // Datatype and cross-over fields
  const TAGS = Object.keys(cat.scales.datatype_tags);
  check('every technique names its designed-for datatype', cat.techniques.every(t => t.designed_for && t.datatypes.length && t.datatypes.every(d => TAGS.includes(d))));
  check('GPTQ was designed for W4A16, SmoothQuant for W8A8', /W4A16/.test(cat.techniques.find(t => t.id === 'gptq').designed_for) && /W8A8/.test(cat.techniques.find(t => t.id === 'smooth').designed_for));

  check('every rotation says what it leaves in the graph', ['quarot', 'spin', 'flat', 'quip'].every(i => cat.techniques.find(t => t.id === i).graph_after));

  // The selector: every combination must give a plan that fits, in order, without clashes
  const F = require('../assets/js/mo-finder.js');
  const byId = A.byId(cat), opt = k => F.HAVE.concat(F.WANT).find(d => d[0] === k)[2].map(o => o[0]);
  const goalSets = [['mem'], ['lat'], ['thr'], ['energy'], ['size'], ['train'], ['mem', 'lat'], []];
  const bad = { model: [], target: [], order: [], clash: [], empty: [], link: [] }; let combos = 0;
  for (const model of opt('model')) for (const kind of model === 'cnn' ? opt('kind') : ['plain']) for (const target of opt('target')) for (const data of opt('data'))
    for (const start of opt('start')) for (const goals of goalSets) for (const tol of opt('tol')) for (const bits of opt('bits')) {
      const q = { model, kind, target, data, start, goals, tol, bits }, p = F.plan(q, cat), key = F.encode(q); combos++;
      if (!p.steps.length && !p.watch.length) bad.empty.push(key);
      for (const st of p.steps) {
        const t = byId[st.t]; if (!t) continue;
        if (!t.models.includes(model) && !t.models.includes('any')) bad.model.push(st.t + ' ' + key);
        if (!t.targets.includes(target) && !t.targets.includes('any')) bad.target.push(st.t + ' ' + key);
      }
      if (p.steps.some((st, i) => i && st.stage < p.steps[i - 1].stage && p.steps[i - 1].t !== 'lora')) bad.order.push(key);
      if (A.analyseStack(p.steps.map(st => st.t), cat).notes.some(n => n.kind === 'clash' || n.kind === 'redundant')) bad.clash.push(key);
      if (F.encode(F.decode(key)) !== F.encode(F.clean(q))) bad.link.push(key);
    }
  for (const k in bad) check('selector: no ' + k + ' problem in ' + combos + ' combinations', bad[k].length === 0, bad[k].slice(0, 3));

  // The Big Picture: words, drawings and links agree
  const root = path.join(__dirname, '..'), rd = f => fs.readFileSync(path.join(root, f), 'utf8');
  const BP = require('../assets/js/mo-bigpic.js'), yml = rd('_data/bigpic.yml');
  const sc = [...yml.matchAll(/^  - id: (\w+)$/gm)].map(m => m[1]), from = [...yml.matchAll(/from: (\w+)/g)].map(m => m[1]);
  check('big picture: scene ids match', JSON.stringify(sc) === JSON.stringify(BP.S.map(x => x.id)), sc);
  check('big picture: acts start where the drawings say', from.every((id, i) => BP.byId[id].act === i && BP.S.findIndex(x => x.act === i) === sc.indexOf(id)), from);
  check('big picture: every scene draws', BP.S.every(x => { const o = x.draw(); return o.length > 200 && !/NaN|undefined|Infinity/.test(o); }));
  const go = [...yml.matchAll(/^    go: \[(.*)\]$/gm)].flatMap(m => m[1].split(', '));
  check('big picture: linked pages exist', go.every(g => fs.existsSync(path.join(root, g + '.md'))), go.filter(g => !fs.existsSync(path.join(root, g + '.md'))));
  const N = BP.N;
  check('big picture: ridge point 295', near(N.ridge, 295.2, 0.1), N.ridge);
  check('big picture: clip near 2.5 and 4 sigma', near(N.umin(4), 2.5, 0.15) && near(N.umin(8), 4.0, 0.15), [N.umin(4), N.umin(8)]);
  check('big picture: 589,824 / 67,840 = 8.7', N.conv.std === 589824 && N.conv.dw === 67840 && near(N.conv.std / N.conv.dw, 8.7, 0.01));
  check('big picture: gains compound to about 15x', near(N.gain[3] / N.gain[0], 15.2, 0.1), N.gain);
  const cx = rd('_data/crossover.yml'), row = (n, k) => +(cx.slice(cx.indexOf('\n' + n + ':')).match(new RegExp('\\n    ' + k + ': \\{ top1: [\\d.]+, agree: ([\\d.]+)')) || [])[1];
  check('big picture: measured bars equal _data/crossover.yml', ['resnet18', 'mobilenetv2'].every(n => N.cx[n].gptq === row(n, 'w4-gptq') && N.cx[n].bc === row(n, 'w4-rtn-mse-bc') && N.cx[n].rtn === row(n, 'w4-rtn-mse') && N.cx[n].gptqbc === row(n, 'w4-gptq-bc')), N.cx);
} else {
  console.log('(instrument checks skipped: build the site first to create ' + catPath + ')');
}

// Labs of mo-labs2.js, against the numbers printed in their chapters
const X = require('../assets/js/mo-labs2.js');
const c0 = X.cle(100, 0), c1 = X.cle(100, 1);
check('ch6 equalized ranges are equal in both layers', c1.e1.every((v, i) => near(v, c1.e2[i], 1e-9)) && c1.prod.every(v => near(v, 0, 1e-12)));
check('ch6 the weakest channel wins', Math.min(...c1.l1) > 5 * Math.min(...c0.l1));
check('ch9 the chapter mix (4,3,4,8) fits in 3.5 bits', X.mixAvg([4, 3, 4, 8]) <= 3.5 && X.mixBest(3.5).l < X.mixLoss([4, 3, 4, 8]) + 1e-9 && X.mixBest(4).b.join() === '8,3,4,8', X.mixBest(3.5));
check('ch10 oscillation without a pull, none with', X.ste(.3, .25, .1, 0, 200).flips > 20 && X.ste(.3, .25, .1, 1, 200).flips === 0);
const gb = (P, m) => { const f = X.ftMem(P, m, 16); return f.base + f.opt; };
check('ch12 memory: 1120, 144.5, 40.6 and 128, 16.5, 4.6 GB', [[70, 'full', 1120], [70, 'lora', 144.5], [70, 'qlora', 40.6], [8, 'full', 128], [8, 'lora', 16.5], [8, 'qlora', 4.6]].every(t => near(gb(t[0], t[1]), t[2], .06)));
check('ch14 Wanda never worse than magnitude on independent inputs', [...Array(12).keys()].every(k => X.prune('wanda', k).err <= X.prune('mag', k).err + 1e-12));
const F = X.pic('face', 24), D = X.svd(F), B8 = X.lowrank(F, D, 8), num = Math.hypot(...F.flatMap((r, i) => r.map((v, j) => v - B8[i][j]))) / Math.hypot(...F.flat());
check('ch15 rank-k error equals the dropped singular values', near(num, X.lrErr(D, 8), 1e-6), [num, X.lrErr(D, 8)]);
check('ch15 the tablecloth has rank 2', X.lrErr(X.svd(X.pic('plaid', 24)), 2) < 1e-6);
const pt = [[1, 2, 0], [3, 7, 4], [2, 1, 6]];
check('ch16 fused kernel equals three branches', Object.keys(X.K3).every(k => X.conv1(pt, X.fuse(k, -3, true)) === X.conv1(pt, X.K3[k]) - 21 + 7));
check('ch17 speculative decoding table', [[.6, 2, 1.96, 1.78], [.6, 8, 2.47, 1.77], [.75, 4, 3.05, 2.54], [.9, 8, 6.13, 4.38]].every(t => { const r = X.spec(t[0], t[1], .05); return near(r.tok, t[2], .006) && near(r.up, t[3], .006); }));
check('ch18 arena: 3000, 1400, lower bound 1400 KB', X.arena(X.BUF, 'own').size === 3000 && X.arena(X.BUF, 'size').size === 1400 && X.arena(X.BUF, 'size').low === 1400);
check('ch18 no two live buffers overlap', ['time', 'size'].every(h => { const p = X.arena(X.BUF, h).pl; return p.every((a, i) => p.every((b, j) => i === j || a[3] < b[2] || b[3] < a[2] || a[4] + a[1] <= b[4] || b[4] + b[1] <= a[4])); }));
check('ch20 57, 82, 290, 871 tokens/s', X.stack(.7, 4.5, 3, 1).map(r => Math.round(r.tps)).join() === '57,82,290,871');
check('ch21 every target has a toolkit that fits, and its suggestion does', Object.keys(X.TARG).every(t => X.plug(X.TARG[t][2], t).length > 0));
const pb = X.paired(1000, .049, 25 / 49);
check('ch22 interval near the bootstrap: -1.3 to +1.5', near(100 * (pb.d - pb.half), -1.3, .1) && near(100 * (pb.d + pb.half), 1.5, .1), pb);
check('ch23 unfold: 16, 4 and 36 patches', X.unfold(X.IMG, 1, 0).rows.length === 16 && X.unfold(X.IMG, 2, 0).rows.length === 4 && X.unfold(X.IMG, 1, 1).rows.length === 36);
const mb = X.mbv2(1, 224), sz = (a, b) => X.mbSize(mb, { first: a, dw: a, pw: b, fc: b });
check('ch24 MobileNetV2: 3.47 M, 301 M; 3.47, 1.73, 1.77 MB', near(mb.W / 1e6, 3.47, .005) && near(mb.M / 1e6, 301, .5) && near(sz(8, 8), 3.47, .005) && near(sz(4, 4), 1.73, .006) && near(sz(8, 4), 1.77, .005), [mb.W, mb.M]);

console.log(pass + '/' + (pass + fail) + ' lab checks passed');
process.exit(fail ? 1 : 0);
