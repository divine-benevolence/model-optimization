#!/usr/bin/env node
/* Checks every formula. Usage: node tools/test_math.js [_site]
   1. Each $…$ / $$…$$ in the Markdown reaches the built page unchanged (kramdown eats \| \{ and turns a bare | into a table).
   2. KaTeX can render it. */
'use strict';
const fs = require('fs'), path = require('path');
const katex = require('../assets/vendor/katex/katex.min.js');
const root = path.join(__dirname, '..'), site = process.argv[2] || path.join(root, '_site');
const unesc = s => s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&nbsp;/g, ' ').replace(/&amp;/g, '&');
const squash = s => s.replace(/\s+/g, '');
const tok = /(^```[\s\S]*?^```|^~~~[\s\S]*?^~~~|<pre[\s\S]*?<\/pre>|`[^`\n]*`)|\$\$([\s\S]+?)\$\$|(?<!\\)\$([^$\n]+?)\$/gm;
let n = 0, bad = 0;
const { pseudo } = require('../assets/js/mo-math.js');
for (const [a, b] of [
  ['s_j ← a_j^α / w_j^(1−α)', 's<sub>j</sub> ← a<sub>j</sub><sup>α</sup> / w<sub>j</sub><sup>1−α</sup>'],
  ['W_qkv, W_lm_head', 'W<sub>qkv</sub>, W<sub>lm_head</sub>'], ['Σ_{ℓ,b} x_{ℓ,b}', 'Σ<sub>ℓ,b</sub> x<sub>ℓ,b</sub>'],
  ['−2^(b_w−1)', '−2<sup>b<sub>w</sub>−1</sup>'], ['i < b_w', 'i &lt; b<sub>w</sub>'], ['‖W‖²_F', '‖W‖²<sub>F</sub>'], ['Σ_r^½ V_rᵀ', 'Σ<sub>r</sub><sup>½</sup> V<sub>r</sub>ᵀ'],
  ['softmax(α)_o · |x|^β', 'softmax(α)<sub>o</sub> · |x|<sup>β</sup>'], ['w_q² / 2[H⁻¹]_qq', 'w<sub>q</sub>² / 2[H⁻¹]<sub>qq</sub>'],
  ['lm_head Q4_K_M use_dora round_high_mul stacks_with', null]]) {
  n++; if (pseudo(a) !== b) { bad++; console.log('PSEUDO', a, '→', pseudo(a)); }
}
for (const f of fs.readdirSync(root).filter(f => f.endsWith('.md')).sort()) {
  const out = path.join(site, f.replace(/\.md$/, '.html'));
  if (!fs.existsSync(out)) continue;
  const src = fs.readFileSync(path.join(root, f), 'utf8');
  const built = squash(unesc(fs.readFileSync(out, 'utf8').replace(/<(?!\/?(em|strong|td|tr)\b)[^>]+>/g, '')));
  for (const m of src.matchAll(tok)) {
    const tex = m[2] || m[3]; if (!tex) continue;
    n++;
    const at = f + ':' + src.slice(0, m.index).split('\n').length, t = unesc(tex);
    if (!built.includes(squash(t))) { bad++; console.log('CHANGED BY MARKDOWN', at, tex); }
    try { katex.renderToString(t, { displayMode: !!m[2], throwOnError: true, strict: 'ignore' }); } catch (e) { bad++; console.log('KATEX', at, tex, '→', e.message); }
  }
}
console.log((n - bad) + '/' + n + ' formulas render');
process.exit(bad || !n ? 1 : 0);
