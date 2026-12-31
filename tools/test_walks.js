#!/usr/bin/env node
/* Checks the step-by-step walkthroughs (assets/js/walk*.js). The same file in every guide: change it everywhere at once.
     node tools/test_walks.js [folder with walk.js]
   For every walkthrough and every combination of its settings: the steps run, no value is NaN, every tensor is defined where it
   appears, nothing is read before it exists, and brackets in formulas are balanced. Then the numbers of some worked examples.
   In the Markdown sources: every data-walk exists, and every walkthrough is closed by default. */
'use strict';
const fs = require('fs'), path = require('path'), root = path.join(__dirname, '..');
const dir = process.argv[2] ? path.resolve(process.argv[2]) : path.join(root, 'assets', 'js');
const WALK = require(path.join(dir, 'walk.js')), packs = {};
let pass = 0, fail = 0;
const ok = (c, m) => { if (c) pass++; else { fail++; console.log('FAIL', m); } };
for (const f of fs.readdirSync(dir).filter(f => /^walk-.+\.js$/.test(f)).sort()) { const before = new Set(Object.keys(WALK.defs)); require(path.join(dir, f)); packs[f.slice(5, -3)] = Object.keys(WALK.defs).filter(k => !before.has(k)); }

const flat = WALK.h.flat, str = s => String(s === undefined ? '' : s);
const bal = s => { let d = 0; for (const ch of str(s)) { if (ch === '{') d++; if (ch === '}') d--; if (d < 0) return false; } return d === 0; };
const bad = s => /NaN|undefined|\[object|null/.test(str(s));
for (const id of Object.keys(WALK.defs)) {
  const d = WALK.defs[id]; ok(d.t && d.task && d.given && d.run, `${id}: title, task, given and run`);
  let combos = [{}]; for (const k of d.ctl || []) { ok(k.o.some(o => o[0] === k.v), `${id}: default of ${k.k} is one of its options`); combos = combos.flatMap(c => k.o.map(o => ({ ...c, [k.k]: o[0] }))); }
  for (const c of combos) {
    const at = `${id} ${JSON.stringify(c)}`; let R;
    try { R = WALK.exec(d, c); } catch (e) { ok(false, `${at}: ${e.message}`); continue; }
    ok(R.steps.length >= 3, `${at}: at least three steps`);
    for (const T of R.given) ok(T.def, `${at}: ${T.name} is defined`);
    for (const s of R.steps) {
      const w = `${at} step ${s.no}`;
      ok(s.t && s.f && bal(s.t) && bal(s.f) && bal(s.say) && !bad(s.f), `${w}: title and formula: ${s.f}`); ok(!bad(s.say), `${w}: text: ${s.say}`);
      ok(s.writes.length > 0, `${w}: produces something`);
      for (const T of s.writes) {
        ok(T.def, `${w}: ${T.name} is defined`); const v = flat(T.v); ok(v.length > 0 && v.every(x => typeof x === 'string' ? !bad(x) : typeof x === 'number' && (isFinite(x) || /fp16/.test(T.ty))), `${w}: ${T.name} holds numbers: ${v.slice(0, 6)}`);
        if (WALK.h.is2(T.v)) ok(T.v.every(r => r.length === T.v[0].length), `${w}: ${T.name} is rectangular`);
        if (/^u?int|^bool|^bit$|ternary/.test(T.ty)) ok(v.every(x => typeof x === 'string' || Number.isInteger(x)), `${w}: ${T.name} is ${T.ty} but holds ${v.filter(x => !Number.isInteger(x)).slice(0, 3)}`);
        const m = /^(u?)int([2-9])$/.exec(T.ty); if (m) { const lo = m[1] ? 0 : -(2 ** (m[2] - 1)), hi = m[1] ? 2 ** m[2] - 1 : 2 ** (m[2] - 1) - 1; ok(v.every(x => typeof x === 'string' || x >= lo && x <= hi), `${w}: ${T.name} fits ${T.ty}`); }
      }
      for (const k of Object.keys(s.cells)) {
        const T = s.writes.find(x => x.name === k), M = WALK.h.is2(T.v) ? T.v : Array.isArray(T.v) ? [T.v] : [[T.v]];
        s.cells[k].forEach((r, i) => r.forEach((t, j) => {
          ok(!bad(t) && bal(t), `${w}: cell ${k}[${i}][${j}]: ${t}`);
          /* "… = number" at the end of the line must be the number in the cell */
          const e = /(?:=|→) ([−-]?\d[\d.]*)$/.exec(str(t)), x = M[i][j]; if (e && typeof x === 'number') { const v = +e[1].replace('−', '-'), q = 10 ** -((e[1].split('.')[1] || '').length); ok(Math.abs(v - x) <= q * 0.501 + 1e-9 * Math.abs(x), `${w}: cell ${k}[${i}][${j}] holds ${x}, its arithmetic ends in ${t}`); }
        }));
      }
    }
  }
}

/* worked examples */
const near = (a, b, t) => Math.abs(a - b) <= (t || 1e-9), get = (id, c) => { if (!WALK.defs[id]) return null; const R = WALK.exec(WALK.defs[id], { ...WALK.defaults(WALK.defs[id]), ...c }); return R.steps[R.steps.length - 1].mem; };
const ex = (id, c, f, m) => { const g = get(id, c); if (g) ok(f(k => g[k].v), `${id}: ${m}`); };
ex('minmax', {}, v => near(v('s'), 1.01 / 255) && v('z') === -14 && v('q')[0][0] === -128 && v('q')[1][1] === 127, '−0.45 … 0.56 in signed asymmetric int8 gives s = 1.01/255, z = −14, codes −128 and 127');
ex('minmax', { sch: 'sym' }, v => near(v('s'), 0.56 / 127) && v('z') === 0 && v('q')[0][0] === -102, 'symmetric: s = 0.56/127, −0.45 → −102');
ex('aciq', { b: 4 }, v => near(v('u'), 5.03, 0.006), 'Laplace ratio at 4 bits is 5.03');
ex('aciq', { b: 8 }, v => near(v('u'), 9.90, 0.006), 'Laplace ratio at 8 bits is 9.90');
ex('intconv', {}, v => near(v('ŷ'), v('y'), 0.004), 'the integer convolution agrees with float within one step');
ex('cle', {}, v => v('y').every((x, i) => near(x, v("y'")[i], 1e-9)), 'equalization leaves the function unchanged');
ex('pack', {}, v => v("q'").every((x, i) => x === v('q')[i]), 'unpacking returns the codes');
ex('bitserial', {}, v => v('y') === v('y_{direct}'), 'bit-serial product equals the direct one');
ex('adaround', {}, v => v('L_{AdaRound}') <= v('L_{nearest}') + 1e-9, 'learned rounding is not worse than nearest');
ex('obq', {}, v => v('L_{OBQ}') <= v('L_{nearest}') + 1e-9, 'OBQ is not worse than nearest');
for (const id of Object.keys(WALK.defs)) if (WALK.defs[id].check) { const bads = WALK.defs[id].check(c => { const g = get(id, c || {}); return k => { if (!g[k]) throw new Error(id + ' has no ' + k); return g[k].v; }; }, near); for (const [c, m] of bads) ok(c, `${id}: ${m}`); }

/* the pages */
let used = 0; const walkDir = (d, o) => { for (const e of fs.readdirSync(d, { withFileTypes: true })) { if (/^(_site|node_modules|vendor|\.git|\.github|tools)$/.test(e.name)) continue; const p = path.join(d, e.name); if (e.isDirectory()) walkDir(p, o); else if (/\.(md|html)$/.test(e.name)) o.push(p); } return o; };
if (!process.argv[2]) for (const p of walkDir(root, [])) {
  if (/^(CLAUDE|PROMPT)\.md$/.test(path.basename(p))) continue; const t = fs.readFileSync(p, 'utf8').replace(/```[\s\S]*?```/g, '');
  for (const m of t.matchAll(/<details([^>]*)data-walk="([^"]*)"([^>]*)>/g)) { const [pk, id] = m[2].split('/'); used++; ok(packs[pk] && packs[pk].includes(id), `${path.basename(p)}: no walkthrough ${m[2]}`); ok(!/\bopen\b/.test(m[1] + m[3]), `${path.basename(p)}: ${m[2]} must be closed by default`); }
}
console.log(`${pass}/${pass + fail} walkthrough checks passed · ${Object.keys(WALK.defs).length} walkthroughs` + (process.argv[2] ? '' : `, used ${used} times`));
process.exit(fail ? 1 : 0);
