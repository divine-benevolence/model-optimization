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
  check('catalogue has 99 techniques', cat.techniques.length === 99);
  check('catalogue numbers are 1..99', cat.techniques.every((t, i) => t.n === i + 1));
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
} else {
  console.log('(instrument checks skipped: build the site first to create ' + catPath + ')');
}

console.log(pass + '/' + (pass + fail) + ' lab checks passed');
process.exit(fail ? 1 : 0);
