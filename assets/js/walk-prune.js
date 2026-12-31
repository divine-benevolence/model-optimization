/* walk-prune.js: sparsity, pruning, low rank and weight sharing. Loaded by walk.js; the same file in every guide that uses it. */
(function () {
'use strict';
const WALK = typeof module !== 'undefined' && module.exports ? require('./walk.js') : window.WALK;
const { map, zip, flat, sum, mean, max, amax, mse, T, dot, mul, range, clip, rne, n, sg, list, norm, inv, sq, fq, hess, svd } = WALK.h, R = WALK.R18, add = WALK.add;
const N1 = x => n(x, 1), N2 = x => n(x, 2), N3 = x => n(x, 3), N4 = x => n(x, 4), N5 = x => n(x, 5), sub = (A, B) => zip(A, B, (x, y) => x - y), had = (A, B) => zip(A, B, (x, y) => x * y), nz = A => flat(A).filter(v => v !== 0).length;
const top = (A, k) => { const f = flat(A).map((v, i) => [v, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, k).map(v => v[1]), c = A[0].length; return map(A, (v, i, j) => f.includes(i * c + j) ? 1 : 0); };
const SP = (v, l) => ({ k: 'p', label: 'Sparsity', v, o: l.map(x => [x, x * 100 + ' %']) });

add('magprune', {
  t: 'Magnitude pruning with a gradual schedule',
  task: 'The smallest weights of a layer are set to zero, a few more every time, with training in between. The schedule removes many weights early and few at the end.',
  ctl: [{ k: 'S', label: 'Final sparsity', v: 0.75, o: [[0.5, '50 %'], [0.75, '75 %'], [0.875, '87.5 %']] }],
  given: () => ({ W: [R.A, 'Four real output channels of ResNet-18 with four weights each.', {}] }),
  run({ W }, c, s) {
    const N = 16, st = [0, 1, 2, 3, 4], sc = st.map(t => c.S * (1 - (1 - t / 4) ** 3)); let w = W;
    s('Write the schedule', 'S_t = S_f · (1 − (1 − @{t}{T})^3)', [], { 'S_t': [sc, 'share of zeros after each pruning event', { c: st.map(t => 't = ' + t) }] }, `S_f = ${c.S}, T = 4 events`, (i, j) => `${c.S} · (1 − (1 − ${j}/4)^3) = ${N3(sc[j])}`);
    for (const t of [1, 4]) {
      const k = Math.round(sc[t] * N), a = map(w, Math.abs), so = flat(a).slice().sort((x, y) => x - y), th = k ? so[k - 1] : 0, M = map(a, v => v > th ? 1 : 0), w2 = had(w, M);
      s(t === 1 ? 'Event 1: find the threshold' : 'Event 4: find the last threshold', 'k = S_t · N,   θ = k-th smallest |W|', ['W', 'S_t'], { k: [k, 'number of weights that must be zero by now', 'int32'], θ: [th, 'largest magnitude that is still removed'] }, `k = ${N3(sc[t])} · ${N} ≈ ${k}`);
      s(t === 1 ? 'Build the mask and apply it' : 'Apply the final mask', 'M = [|W| > θ],   W ← W ⊙ M', ['W', 'θ'], { M: [M, '1 for weights that stay', 'bool'], W: [w2] }, `${N - nz(w2)} of ${N} are zero`, { M: (i, j) => `|${N3(w[i][j])}| ${M[i][j] ? '>' : '≤'} ${N3(th)}` });
      if (t === 1) { const w3 = map(w2, (v, i, j) => v ? v * (1 + 0.06 * Math.sin(3 * i + 5 * j)) : 0); s('Train in between', 'W ← (W − η · G) ⊙ M', ['W', 'M'], { W: [w3] }, 'The weights that are left move to make up for the lost ones. The small changes here are only an example. Events 2 and 3 work like event 1.'); w = w3; }
      else w = w2;
    }
    s('Store the result', 'values and column indices of W ≠ 0', ['W'], { v: [flat(w).filter(v => v !== 0), 'weights that are stored'], c: [flat(map(w, (v, i, j) => v !== 0 ? j : -1)).filter(v => v >= 0), 'their columns', 'int8'] }, `${nz(w)} values and ${nz(w)} indices instead of 16 values. An ordinary dense kernel would still do all 16 multiplications.`);
  }
});

add('obs', {
  t: 'Optimal Brain Damage and Optimal Brain Surgeon: ask the curvature',
  task: 'A small weight can matter a lot if the loss is steep around it. OBD uses the diagonal of the Hessian to estimate the damage. OBS uses the full inverse and also corrects the weights that stay.',
  given: () => ({ w: [[0.2, 1.1, -0.6, 0.35], 'Four weights of a trained model.', { d: 2 }], H: [[[8.0, 0.5, 0.0, 1.0], [0.5, 0.6, 0.2, 0.0], [0.0, 0.2, 0.9, 0.3], [1.0, 0.0, 0.3, 4.0]], 'Hessian of the loss at this point.', { d: 1 }] }),
  run({ w, H }, c, s) {
    const P = inv(H), L = d => 0.5 * dot(H.map(r => dot(r, d)), d), am = a => a.indexOf(Math.min(...a)), m = am(w.map(Math.abs)), sd = w.map((v, i) => H[i][i] * v * v / 2), so = w.map((v, i) => v * v / (2 * P[i][i])), q = am(sd), p = am(so), dl = P.map(r => -w[p] / P[p][p] * r[p]), w2 = w.map((v, i) => i === p ? 0 : v + dl[i]);
    s('What magnitude would choose', 'i_{mag} = argmin |w|', ['w'], { 'i_{mag}': [m + 1, 'the smallest weight', 'int32'] }, `removing it costs ½ H_{ii} w_i^2 = ${N4(sd[m])}`);
    s('OBD: damage from the diagonal', 'd = ½ · diag(H) · w^2', ['H', 'w'], { d: [sd, 'estimated increase of the loss; the framed weight is removed', { d: 4, hl: (i, j) => j === q }] }, `OBD removes weight ${q + 1}`, (i, j) => `½ · ${N1(H[j][j])} · (${N2(w[j])})^2 = ${N4(sd[j])}`);
    s('Invert the Hessian', 'P = H^{−1}', ['H'], { P: [P, 'inverse Hessian'] }, '');
    s('OBS: damage when the others may adjust', 'c = @{w^2}{2 · diag(P)}', ['w', 'P'], { c: [so, 'smaller than d, because the other weights compensate', { d: 4, hl: (i, j) => j === p }] }, `OBS removes weight ${p + 1}`, (i, j) => `@{(${N2(w[j])})^2}{2 · ${N3(P[j][j])}} = ${N4(so[j])}`);
    s('Remove it and correct the rest', 'w ← w − @{w_p}{P_{pp}} · P_{:p}', ['w', 'P', 'c'], { w: [w2] }, `p = ${p + 1}`, (i, j) => j === p ? 'removed' : `${N2(w[j])} ${sg(dl[j], 3)} = ${N3(w2[j])}`);
    s('Compare the damage', 'ΔL = ½ δ^T H δ', ['H'], { ΔL: [[L(w.map((v, i) => i === m ? -v : 0)), L(w.map((v, i) => i === q ? -v : 0)), L(w2.map((v, i) => v - w[i]))], 'increase of the loss in this quadratic model', { d: 4, c: ['magnitude', 'OBD', 'OBS'] }] }, '');
  }
});

add('movement', {
  t: 'Movement pruning: keep the weights that are growing',
  task: 'When a pretrained model is fine-tuned, a weight may be large only because it was large before. Movement pruning looks at the direction of travel: weights that move away from zero stay, weights that move towards zero go.',
  ctl: [SP(0.5, [0.25, 0.5, 0.75])],
  given: () => ({ W: [[[0.9, -0.1, 0.4], [-0.7, 0.15, 0.05]], 'Pretrained weights.', { d: 2 }], 'G_1': [[[0.5, 0.6, -0.1], [-0.6, -0.4, 0.1]], 'Gradient in the first step.', { d: 1 }], 'G_2': [[[0.4, 0.5, -0.2], [-0.3, -0.5, 0.0]], 'Gradient in the second step.', { d: 1 }] }),
  run({ W, 'G_1': A, 'G_2': B }, c, s) {
    const e = 0.2, W1 = zip(W, A, (w, g) => w - e * g), W2 = zip(W1, B, (w, g) => w - e * g), S1 = zip(W, A, (w, g) => -w * g), S2 = zip(S1, had(W1, B), (a, b) => a - b), k = Math.round(6 * (1 - c.p)), M = top(S2, k), Mm = top(map(W2, Math.abs), k);
    s('Start the scores', 'S = −G_1 ⊙ W', ['G_1', 'W'], { S: [S1, 'positive if the step moves the weight away from zero'] }, '', (i, j) => `−(${N1(A[i][j])})(${N2(W[i][j])}) = ${N3(S1[i][j])}`);
    s('Train a step', 'W ← W − η · G_1', ['W', 'G_1'], { W: [W1] }, `η = ${e}`, (i, j) => `${N2(W[i][j])} − ${e} · (${N1(A[i][j])}) = ${N3(W1[i][j])}`);
    s('Add up the scores', 'S ← S − G_2 ⊙ W', ['S', 'G_2', 'W'], { S: [S2] }, 'In practice S is a parameter that receives exactly this gradient through the mask.', (i, j) => `${N3(S1[i][j])} − (${N1(B[i][j])})(${N3(W1[i][j])}) = ${N3(S2[i][j])}`);
    s('Train another step', 'W ← W − η · G_2', ['W', 'G_2'], { W: [W2] }, '');
    s('Keep the highest scores', 'M = top-k(S),   W_p = W ⊙ M', ['S', 'W'], { M: [M, 'mask by movement', 'bool'], 'W_p': [had(W2, M), 'pruned weights'] }, `k = ${k} of 6`);
    s('Magnitude would have chosen', 'M_{mag} = top-k(|W|)', ['W'], { 'M_{mag}': [Mm, 'mask by size; framed cells differ', { ty: 'bool', hl: (i, j) => M[i][j] !== Mm[i][j] }] }, 'The large weights that shrink are kept by size and dropped by movement.');
  }
});

add('lth', {
  t: 'The lottery ticket: train, prune, rewind',
  task: 'Train a network, prune the small weights, then set the ones that are left back to their values from the beginning and train again. Some of these sparse networks reach the accuracy of the dense one.',
  ctl: [{ k: 'r', label: 'Rounds', v: 2, o: [[1, '1'], [2, '2'], [3, '3']] }],
  given: () => ({ 'W_0': [[[0.31, -0.12, 0.05, 0.22], [-0.27, 0.18, -0.09, 0.14]], 'Weights at initialisation. A copy is kept.', { d: 2 }], G: [[[0.9, -0.2, 0.05, -0.3], [-0.1, 1.1, -0.7, 0.02]], 'What training adds to each weight (example).', { d: 2 }] }),
  run({ 'W_0': W0, G }, c, s) {
    let M = map(W0, () => 1); s('Start with a full mask', 'M = 1', ['W_0'], { M: [M, 'which connections exist', 'bool'] }, '');
    for (let r = 1; r <= c.r; r++) {
      const M0 = M, W = had(zip(W0, G, (a, b) => a + b), M0), k = Math.round(nz(M0) * 0.7), M2 = had(top(map(W, Math.abs), k), M0);
      s(`Round ${r}: train the masked network`, 'W = (W_0 + G) ⊙ M', ['W_0', 'G', 'M'], { W: [W, 'trained weights; removed connections stay at zero', { d: 2 }] }, 'Training starts from W_0 each time.', (i, j) => `(${N2(W0[i][j])} + ${N2(G[i][j])}) · ${M0[i][j]} = ${N2(W[i][j])}`);
      s(`Round ${r}: prune 30 % of what is left`, 'M ← top 70 % of |W|', ['W', 'M'], { M: [M2] }, `${nz(M0)} connections become ${nz(M2)}`); M = M2;
    }
    s('Rewind', 'ticket = W_0 ⊙ M', ['W_0', 'M'], { ticket: [had(W0, M), 'the sparse network with its original starting values', { d: 2 }] }, `${nz(M)} of 8 weights. For large networks one rewinds to an early step instead of step 0.`);
  }
});

add('sparsegpt', {
  t: 'SparseGPT: prune a column and repair the rest',
  task: 'GPTQ with zeros instead of grid points. For each row, the weights with the least cost are set to zero, and the error is passed on to the columns that follow. Weights and inputs are real ResNet-18 numbers.',
  ctl: [SP(0.5, [0.25, 0.5, 0.75])],
  given: () => ({ W: [[R.A[1], R.A[2]], 'Two output channels × four inputs.', {}], X: [R.X, 'Eight inputs.', {}] }),
  run({ W, X }, c, s) {
    const H = hess(X, 0.01), k = Math.round(4 * c.p); let P = inv(H), V = W; const C = W.map(r => r.map((v, j) => v * v / P[j][j])), M = C.map(r => top([r.map(v => -v)], k)[0].map(v => 1 - v));
    s('Collect and invert the Hessian', 'H = @{2}{N} X^T X + λI,   P = H^{−1}', ['X'], { H: [H, 'curvature of the output error', { d: 1 }], P: [P, 'its inverse'] }, 'λ is 1 % of the mean diagonal.');
    s('Score the weights', 'C_{ij} = @{W_{ij}^2}{P_{jj}}', ['W', 'P'], { C: [C, 'cost of removing each weight'] }, '', (i, j) => `@{(${N3(W[i][j])})^2}{${N3(P[j][j])}} = ${N3(C[i][j])}`);
    s('Choose the mask of each row', 'M = 0 for the cheapest weights of the row', ['C'], { M: [M, '1 for weights that stay', 'bool'], V: [V, 'working copy of the weights'] }, `${k} of 4 are removed. SparseGPT chooses in blocks of 128 columns, with the scores of that moment.`);
    for (let j = 0; j < 4; j++) {
      const V0 = V, P0 = P, e = V.map((r, i) => M[i][j] ? 0 : r[j] / P0[j][j]); if (e.some(v => v)) {
        V = V.map((r, i) => r.map((v, q) => q < j ? v : q === j ? (M[i][j] ? v : 0) : v - e[i] * P0[j][q]));
        s(`Column ${j + 1}: zero and compensate`, 'e = (1 − M_{:j}) · @{V_{:j}}{P_{jj}},   V_{:q} ← V_{:q} − e · P_{jq}   for q ≥ j', ['V', 'M', 'P'], { e: [e, 'error of this column; 0 for rows that keep the weight', { d: 4 }], V: [V] }, '', { V: (i, q) => q < j ? 'already final' : `${N3(V0[i][q])} − (${N4(e[i])})(${N4(P0[j][q])}) = ${N3(V[i][q])}` });
      }
      P = P0.map((r, a) => r.map((x, b) => a <= j || b <= j ? 0 : x - P0[a][j] * P0[j][b] / P0[j][j]));
      if (j < 3 && M.some(r => r.slice(j + 1).some(v => !v))) s(`Remove column ${j + 1} from the inverse`, 'P ← P − @{P_{:j} P_{j:}}{P_{jj}}', ['P'], { P: [P] }, '');
    }
    const L = D => sub(D, W).map(r => 0.5 * dot(H.map(h => dot(h, r)), r)), mg = had(W, W.map(r => top([r.map(Math.abs)], 4 - k)[0]));
    s('Compare', 'L = ½ diag((V − W) H (V − W)^T)', ['V', 'W', 'H'], { L: [L(V), 'output error of each row after SparseGPT', { d: 3 }], 'L_{mag}': [L(mg), 'output error if the smallest weights are simply removed', { d: 3 }] }, `sum: ${N3(sum(L(V)))} against ${N3(sum(L(mg)))}`);
  }
});

add('wanda', {
  t: 'Wanda: size of the weight times size of its input',
  task: 'A small weight behind a loud input can matter more than a large weight behind a quiet one. Wanda multiplies both and prunes the lowest scores of every row. There is no gradient, no Hessian and no retraining.',
  ctl: [SP(0.5, [0.25, 0.5, 0.75])],
  given: () => ({ W: [[[0.8, 0.05, -0.3, 0.45], [-0.2, 0.12, 0.6, -0.5], [0.35, -0.04, 0.1, 0.7]], 'Weights: 3 outputs × 4 inputs.', { d: 2 }], X: [[[0.2, 6.1, 1.0, 0.5], [-0.3, 5.4, -0.8, 0.7], [0.1, -7.0, 1.3, -0.4]], 'Calibration inputs. Channel 2 is loud.', { d: 1 }] }),
  run({ W, X }, c, s) {
    const a = T(X).map(norm), S = W.map(r => r.map((v, j) => Math.abs(v) * a[j])), k = 4 - Math.round(4 * c.p), M = S.map(r => top([r], k)[0]), Mm = W.map(r => top([r.map(Math.abs)], k)[0]), Y = mul(X, T(W)), e = Z => mse(mul(X, T(had(W, Z))), Y);
    s('Length of every input channel', 'a_j = ‖X_{:j}‖_2', ['X'], { a: [a, 'one number for each input channel'] }, '', (i, j) => `√(${T(X)[j].map(v => `(${N1(v)})^2`).join(' + ')}) = ${N3(a[j])}`);
    s('Score', 'S = |W| · a', ['W', 'a'], { S: [S, 'score of each weight'] }, '', (i, j) => `${N2(Math.abs(W[i][j]))} · ${N3(a[j])} = ${N3(S[i][j])}`);
    s('Keep the best of every row', 'M = top-k of each row of S', ['S'], { M: [M, 'mask', 'bool'] }, `k = ${k} of 4`);
    s('Prune', 'W_p = W ⊙ M', ['W', 'M'], { 'W_p': [had(W, M), 'pruned weights', { d: 2 }] }, '');
    s('Compare with magnitude', 'e = mean((X W_p^T − X W^T)^2)', ['X', 'W_p', 'W'], { 'M_{mag}': [Mm, 'mask by size; framed cells differ', { ty: 'bool', hl: (i, j) => M[i][j] !== Mm[i][j] }], e: [[e(M), e(Mm)], 'output error', { d: 4, c: ['Wanda', 'magnitude'] }] }, '');
  }
});

add('chanprune', {
  t: 'Channel pruning: remove whole filters and shrink both layers',
  task: 'Zeros inside a dense tensor save nothing on most chips. Removing a whole filter does: the output of this layer gets one channel less, and so does the input of the next. The kernels are real ResNet-18 weights.',
  ctl: [{ k: 'r', label: 'Filters to remove', v: 1, o: [[1, '1'], [2, '2']] }],
  given: () => ({ W: [R.K, 'Four filters (one input channel each, 3 × 3).', { ch: [3, 3], r: ['filter 1', 'filter 2', 'filter 3', 'filter 4'] }], V: [[[0.4, -0.2, 0.3, 0.1], [0.1, 0.5, -0.4, 0.6]], 'Next layer (1 × 1): 2 outputs × 4 inputs.', { d: 1 }] }),
  run({ W, V }, c, s) {
    const l = W.map(r => sum(r.map(Math.abs))), o = range(4).sort((a, b) => l[a] - l[b]), rm = o.slice(0, c.r), kp = range(4).filter(i => !rm.includes(i)), W2 = kp.map(i => W[i]), V2 = V.map(r => kp.map(i => r[i])), HW = 56 * 56, C = 64;
    s('Score each filter', 'l_i = Σ |W_i|', ['W'], { l: [l, 'L1 norm of each filter; the framed ones are removed', { hl: (i, j) => rm.includes(j), c: ['filter 1', 'filter 2', 'filter 3', 'filter 4'] }] }, 'Other scores are BatchNorm scales, Taylor expansions, or how similar two filters are.', (i, j) => `Σ |${list(W[j], 2, 9)}| = ${N3(l[j])}`);
    s('Choose what stays', 'K = filters with the largest l', ['l'], { K: [kp.map(i => i + 1), 'filters that stay', 'int32'] }, '');
    s('Cut the layer', "W' = W[K]", ['W', 'K'], { "W'": [W2, 'smaller weight', { ch: [3, 3], r: kp.map(i => 'filter ' + (i + 1)) }] }, `4 filters → ${kp.length}`);
    s('Cut the next layer to match', "V' = V[:, K]", ['V', 'K'], { "V'": [V2, 'its inputs from the removed filters are gone', { d: 1 }] }, 'BatchNorm parameters of the removed channels go as well.');
    s('Count the work', 'MACs = H · W · (k^2 · C_{in} · C_{out})', ["W'", "V'"], { ratio: [[kp.length / 4, kp.length / 4], 'fraction of multiplications left in the two layers', { d: 2, c: ['this layer', 'next layer'] }] }, `Example at 56 × 56 with ${C} inputs: ${n(HW * 9 * C * 4 / 1e6, 2)} million become ${n(HW * 9 * C * kp.length / 1e6, 2)} million. Every ordinary kernel gets the benefit. Fine-tuning follows.`);
  }
});

add('depgraph', {
  t: 'DepGraph: which channels have to go together',
  task: 'In a residual block, two layers are added. If a channel is removed from one, it has to be removed from the other, from the BatchNorm between them, and from everything that reads the sum. A graph finds these groups.',
  given: () => { const L = ['conv1 out', 'bn1', 'conv2 in', 'conv2 out', 'skip', 'next in']; return { D: [[[0, 1, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 0, 1], [0, 0, 0, 1, 1, 0]], 'D[a, b] = 1 if a and b share their channels directly.', { ty: 'bool', r: L, c: L, fix: 1 }], l: [[[1.2, 0.3, 0.9], [0.8, 0.2, 0.7], [1.0, 0.4, 0.6], [0.5, 1.1, 0.2], [0.6, 0.9, 1.4], [0.7, 1.0, 0.8]], 'Norm of every channel in every layer.', { d: 1, r: L, c: ['ch 1', 'ch 2', 'ch 3'] }] }; },
  run({ D, l }, c, s) {
    const L = ['conv1 out', 'bn1', 'conv2 in', 'conv2 out', 'skip', 'next in'], cl = A => map(mul(A, A), (v, i, j) => v + A[i][j] + (i === j ? 1 : 0) > 0 ? 1 : 0), A = cl(cl(D)), g = A.map(r => r.indexOf(1) + 1), ids = [...new Set(g)], S = ids.map(k => range(3).map(j => sum(l.map((r, i) => g[i] === k ? r[j] : 0)))), w = S.map(r => r.indexOf(Math.min(...r)));
    s('Follow the connections as far as they go', 'A = D + D·D + D·D·D + … > 0', ['D'], { A: [A, 'reachable: 1 if a and b belong together', { ty: 'bool', r: L, c: L }] }, '');
    s('Read off the groups', 'g_a = first b with A_{ab} = 1', ['A'], { g: [g, 'group of each layer', { ty: 'int32', c: L }] }, `${ids.length} groups`);
    s('Score a channel over its whole group', 'S = Σ_{a in group} l_a', ['l', 'g'], { S: [S, 'one row for each group', { d: 1, r: ids.map((k, i) => 'group ' + (i + 1)), c: ['ch 1', 'ch 2', 'ch 3'], hl: (i, j) => j === w[i] }] }, 'conv2 out has its weakest channel at 3, but the skip path is strong there. Only the sum decides.');
    s('Remove the weakest channel everywhere in the group', 'l ← l without channel argmin S', ['l', 'S', 'g'], { l: [l.map((r, i) => r.map((v, j) => j === w[ids.indexOf(g[i])] ? 0 : v))] }, `group 1 loses channel ${w[0] + 1}, group 2 loses channel ${w[1] + 1}`);
  }
});

add('amc', {
  t: 'AMC and NetAdapt: how much to remove from each layer',
  task: 'Layers differ in how much time they cost and how much they hurt when pruned. NetAdapt shaves one layer at a time: it tries every layer, measures the accuracy, and keeps the least painful cut.',
  ctl: [{ k: 'B', label: 'Latency limit', v: 7, o: [[9, '9 ms'], [7, '7 ms'], [6, '6 ms']] }],
  given: () => ({ t: [[5, 4, 3], 'Latency of each layer in ms (example figures).', { d: 1, c: ['layer 1', 'layer 2', 'layer 3'] }], h: [[0.4, 1.5, 0.7], 'Accuracy lost for the first 10 % removed from each layer, in points; it grows with every further cut.', { d: 1, c: ['layer 1', 'layer 2', 'layer 3'] }] }),
  run({ t, h }, c, s) {
    const nm = ['layer 1', 'layer 2', 'layer 3']; let k = [0, 0, 0], g = 0, A = 0; const lat = k => t.map((v, i) => v * (1 - 0.1 * k[i]));
    s('Start without cuts', 'T = Σ t', ['t'], { k: [k, 'cuts so far, 10 % each', { ty: 'int32', c: nm }], T: [sum(t), 'latency in ms', { d: 1 }], A: [0, 'accuracy lost', { d: 2 }] }, `limit ${c.B} ms`);
    const log = []; while (sum(lat(k)) > c.B + 1e-9 && g++ < 40) { const cost = h.map((v, i) => k[i] >= 8 ? 1e9 : v * (1 + 0.6 * k[i]) / (0.1 * t[i])), b = cost.indexOf(Math.min(...cost)); const kk = k; A += h[b] * (1 + 0.6 * k[b]); k = k.slice(); k[b]++; log.push(b + 1); if (g === 1) s('Try every layer once', 'c = @{accuracy lost}{time saved} = @{h · (1 + 0.6 k)}{0.1 · t}', ['h', 't', 'k'], { c: [cost, 'price of the next cut in each layer; the framed one is taken', { d: 2, c: nm, hl: (i, j) => j === b }], k: [k], T: [sum(lat(k))], A: [A] }, '', (i, j) => `@{${N1(h[j])} · (1 + 0.6 · ${kk[j]})}{0.1 · ${N1(t[j])}} = ${N2(cost[j])}`); }
    s('Repeat until the limit is met', 'k ← k + 1  for the layer with the lowest c', ['c', 'k', 'T', 'A'], { k: [k], T: [sum(lat(k))], A: [A] }, `order of the cuts: ${log.join(', ')}`);
    s('Read off the ratios', 'ρ = 0.1 · k', ['k'], { ρ: [k.map(v => 0.1 * v), 'share removed from each layer', { d: 1, c: nm }] }, 'AMC trains a reinforcement-learning agent to propose all ratios at once, with the same kind of reward.');
  }
});

add('llmstruct', {
  t: 'Structured pruning of a language model: neurons out, then distil',
  task: 'Minitron ranks the neurons of the feed-forward layers, the heads and the channels by how active they are, cuts the weakest, and trains the smaller model with the original as its teacher.',
  ctl: [{ k: 'r', label: 'Neurons to remove', v: 2, o: [[1, '1'], [2, '2']] }],
  given: () => ({ X: [[[1.0, 0.3], [-0.4, 0.9], [0.7, -0.6]], 'Hidden states of three tokens.', { d: 1 }], U: [[[0.9, -0.2, 0.4, 0.1], [0.1, 0.3, 0.8, -0.2]], 'Feed-forward weights into 4 neurons.', { d: 1 }], V: [[[0.5, 0.2], [0.1, -0.1], [-0.3, 0.7], [0.2, 0.1]], 'Weights out of the neurons.', { d: 1 }] }),
  run({ X, U, V }, c, s) {
    const A = map(mul(X, U), v => Math.max(0, v)), I = T(A).map(r => mean(r.map(Math.abs))), o = range(4).sort((a, b) => I[a] - I[b]).slice(0, c.r), kp = range(4).filter(i => !o.includes(i)), U2 = U.map(r => kp.map(i => r[i])), V2 = kp.map(i => V[i]), Y = mul(A, V), A2 = map(mul(X, U2), v => Math.max(0, v)), Y2 = mul(A2, V2), G = map(mul(T(A2), sub(Y2, Y)), v => v / 3); let v = V2; for (let i = 0; i < 100; i++) v = zip(v, map(mul(T(A2), sub(mul(A2, v), Y)), x => x / 3), (a, b) => a - 0.5 * b);
    s('Run the layer', 'A = ReLU(X U),   Y = A V', ['X', 'U', 'V'], { A: [A, 'activation of each neuron'], Y: [Y, 'output of the original layer'] }, '');
    s('Rank the neurons', 'I_n = mean |A_{:n}|', ['A'], { I: [I, 'importance; the framed neurons are removed', { hl: (i, j) => o.includes(j) }] }, 'One forward pass over some text is enough.');
    s('Cut rows and columns', "U' = U[:, K],   V' = V[K]", ['U', 'V', 'I'], { "U'": [U2, 'narrower input matrix', { d: 1 }], "V'": [V2, 'narrower output matrix', { d: 2 }] }, `4 neurons → ${kp.length}`);
    s('Output of the smaller layer', "Y' = ReLU(X U') V'", ['X', "U'", "V'"], { "Y'": [Y2, 'output before repair'] }, `error ${N5(mse(Y2, Y))}`);
    s('Distil', "V' ← V' − η · A'^T (Y' − Y)", ["V'", "Y'", 'Y'], { G: [G, 'gradient of the first step', { d: 4 }], "V'": [v] }, `after 100 steps the error is ${N5(mse(mul(A2, v), Y))}. Minitron distils the logits, and trains all weights.`);
  }
});

add('expertprune', {
  t: 'REAP: remove the experts that are rarely needed',
  task: 'In a mixture of experts, a router sends each token to a few experts. An expert matters if it is chosen often, with high weight, and writes large outputs. The rest can go, and the router is renormalised.',
  ctl: [{ k: 'r', label: 'Experts to remove', v: 1, o: [[1, '1'], [2, '2']] }],
  given: () => ({ Z: [[[2.1, 0.3, 1.5, -0.4], [1.8, -0.2, 0.4, 0.9], [0.2, 0.1, 2.2, 1.1], [1.6, 0.8, 0.7, -0.5]], 'Router logits: 4 tokens × 4 experts.', { d: 1 }], m: [[1.0, 0.8, 1.1, 0.5], 'Average length of the output of each expert.', { d: 1 }] }),
  run({ Z, m }, c, s) {
    const rt = (Z, al) => { const kk = Z.map(r => { const q = r.map((v, i) => al.includes(i) ? v : -1e9), id = range(4).sort((a, b) => q[b] - q[a]).slice(0, 2), e = r.map((v, i) => id.includes(i) ? Math.exp(v) : 0), t = sum(e); return e.map(v => v / t); }); return kk; }, G = rt(Z, [0, 1, 2, 3]), S = m.map((v, j) => mean(G.map(r => r[j])) * v), o = range(4).sort((a, b) => S[a] - S[b]).slice(0, c.r), kp = range(4).filter(i => !o.includes(i));
    s('Route every token to its two best experts', 'G = softmax of the two largest Z,   0 for the others', ['Z'], { G: [G, 'gate weights; each row sums to 1'] }, '');
    s('Score the experts', 'S_j = m_j · mean_t G_{tj}', ['G', 'm'], { S: [S, 'saliency of each expert; the framed ones are removed', { hl: (i, j) => o.includes(j) }] }, '', (i, j) => `${N1(m[j])} · ${N3(mean(G.map(r => r[j])))} = ${N3(S[j])}`);
    s('Remove the weakest', 'K = experts with the largest S', ['S'], { K: [kp.map(i => i + 1), 'experts that stay', 'int32'] }, 'Weights, router columns and all.');
    s('Route again among the rest', "G' = softmax of the two largest Z among K", ['Z', 'K'], { "G'": [rt(Z, kp), 'new gate weights', { hl: (i, j) => Math.abs(rt(Z, kp)[i][j] - G[i][j]) > 1e-9 }] }, `tokens whose routing changed: ${sum(rt(Z, kp).map((r, i) => mse(r, G[i]) > 1e-12 ? 1 : 0))} of 4`);
  }
});

/* ------------------------------------------------------------------ patterns and dynamic sparsity */
add('nm', {
  t: '2:4 sparsity: two of every four weights',
  task: 'In every group of four neighbouring weights, exactly two are zero. The pattern is regular enough for hardware: a 2-bit index per value tells the multiplier which input to fetch.',
  ctl: [{ k: 'N', label: 'Keep', v: 2, o: [[1, '1 of 4'], [2, '2 of 4'], [3, '3 of 4']] }],
  given: () => ({ W: [[[0.8, -0.1, 0.3, -0.6, 0.05, 0.4, -0.45, 0.2], [0.02, 0.7, -0.65, 0.1, -0.3, 0.25, 0.9, -0.05]], 'Weights: 2 rows, two groups of four in each.', { d: 2 }], x: [[1, 2, -1, 0.5, 3, -2, 1, 0], 'Input vector.', { d: 1 }] }),
  run({ W, x }, c, s) {
    const g = r => [0, 4].flatMap(o => top([r.slice(o, o + 4).map(Math.abs)], c.N)[0]), M = W.map(g), val = W.map((r, i) => r.filter((_, j) => M[i][j])), idx = M.map(r => r.map((v, j) => v ? j % 4 : -1).filter(v => v >= 0)), f = idx.map(r => r.map((k, q) => x[Math.floor(q / c.N) * 4 + k])), y = val.map((r, i) => dot(r, f[i]));
    s('Keep the largest of every group', 'M = top-N of |W| in each group of 4', ['W'], { M: [M, 'mask with the same number of ones in every group', 'bool'] }, `N = ${c.N}`);
    s('Compress', 'v = W[M = 1],   i = position within the group', ['W', 'M'], { v: [val, 'values that are stored', { d: 2 }], i: [idx, '2-bit positions', 'uint2'] }, `${8} weights per row → ${c.N * 2} values and ${c.N * 2} indices`);
    s('Fetch the matching inputs', 'f = x[4 · group + i]', ['x', 'i'], { f: [f, 'inputs that the multipliers receive', { d: 1 }] }, 'This selection is what the hardware adds.', (a, q) => `x_{${Math.floor(q / c.N) * 4 + idx[a][q]}} = ${N1(f[a][q])}`);
    s('Multiply and add', 'y = Σ v · f', ['v', 'f'], { y: [y, 'result of the sparse product'] }, `${c.N * 4} multiplications instead of 16`, (i, j) => `${val[j].map((v, q) => `(${N2(v)})(${N1(f[j][q])})`).join(' + ')} = ${N3(y[j])}`);
    s('Check against the masked dense product', 'y_d = (W ⊙ M) x', ['W', 'M', 'x'], { 'y_d': [had(W, M).map(r => dot(r, x)), 'the same numbers'] }, `without pruning: ${list(W.map(r => dot(r, x)))}`);
  }
});

add('blocksp', {
  t: 'Block sparsity: zeros in tiles that match the vector unit',
  task: 'If whole tiles are zero, a CPU or DSP can skip them and run its dense vector code on the others. One index is needed for each tile instead of one for each weight.',
  ctl: [SP(0.5, [0.25, 0.5, 0.75])],
  given: () => ({ W: [[[0.9, -0.2, 0.05, 0.1], [0.4, 0.7, -0.02, 0.08], [0.3, -0.1, 0.6, -0.8], [0.12, 0.2, 0.5, 0.4]], 'Weights, cut into 2 × 2 tiles.', { d: 2 }], x: [[1, -2, 0.5, 3], 'Input.', { d: 1 }] }),
  run({ W, x }, c, s) {
    const Nn = [0, 1].map(i => [0, 1].map(j => norm([0, 1].flatMap(a => [0, 1].map(b => W[2 * i + a][2 * j + b]))))), k = 4 - Math.round(4 * c.p), B = top(Nn, k), M = map(W, (v, i, j) => B[i >> 1][j >> 1]), Wp = had(W, M), tl = []; map(B, (v, i, j) => { if (v) tl.push([i, j, W[2 * i][2 * j], W[2 * i][2 * j + 1], W[2 * i + 1][2 * j], W[2 * i + 1][2 * j + 1]]); });
    s('Measure every tile', 'N_b = ‖W_{tile b}‖_2', ['W'], { 'N_b': [Nn, 'length of each 2 × 2 tile'] }, '');
    s('Keep the strongest tiles', 'B = top-k(N_b)', ['N_b'], { B: [B, '1 for tiles that stay', 'bool'] }, `k = ${k} of 4`);
    s('Apply', 'W_p = W ⊙ (B ⊗ 1_{2×2})', ['W', 'B'], { 'W_p': [Wp, 'weights with whole tiles at zero', { d: 2 }] }, '');
    s('Store only the tiles', 'one row for each tile: row, column, 4 values', ['W_p', 'B'], { S: [tl, 'block-sparse format', { d: 2, c: ['row', 'col', 'v1', 'v2', 'v3', 'v4'] }] }, `${tl.length} index pairs for ${4 * tl.length} values`);
    s('Multiply tile by tile', 'y = Σ_{tiles} S_{tile} · x[2·col, 2·col + 1]', ['S', 'x'], { y: [Wp.map(r => dot(r, x)), 'result'] }, `${4 * tl.length} multiplications, all in groups of four`);
  }
});

const PT = [[1, 1, 0, 1, 1, 0, 0, 0, 0], [0, 1, 1, 0, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 0, 1, 1, 0], [0, 0, 0, 0, 1, 1, 0, 1, 1]];
add('pattern', {
  t: 'Pattern pruning: every 3 × 3 kernel keeps four weights',
  task: 'PatDNN allows only a few shapes of zeros inside a kernel. The compiler then writes one unrolled loop for each shape. The kernels are real ResNet-18 weights.',
  given: () => ({ W: [R.K, 'Four real 3 × 3 kernels.', { ch: [3, 3], r: ['kernel 1', 'kernel 2', 'kernel 3', 'kernel 4'] }], Π: [PT, 'The four allowed patterns. Each keeps the centre and three neighbours.', { ty: 'bool', ch: [3, 3], r: ['pattern 1', 'pattern 2', 'pattern 3', 'pattern 4'], fix: 1 }] }),
  run({ W, Π: P }, c, s) {
    const E = W.map(w => P.map(p => sum(w.map((v, i) => v * v * p[i])))), b = E.map(r => r.indexOf(Math.max(...r))), M = b.map(k => P[k]), Wp = had(W, M), o = range(4).sort((x, y) => b[x] - b[y]);
    s('Energy that each pattern keeps', 'E_{kp} = Σ_{positions} W_k^2 · Π_p', ['W', 'Π'], { E: [E, 'one row for each kernel, one column for each pattern; the best is framed', { d: 3, r: ['kernel 1', 'kernel 2', 'kernel 3', 'kernel 4'], c: ['pat. 1', 'pat. 2', 'pat. 3', 'pat. 4'], hl: (i, j) => j === b[i] }] }, '');
    s('Assign a pattern to every kernel', 'a_k = argmax_p E_{kp}', ['E'], { a: [b.map(v => v + 1), 'pattern number', 'int32'] }, '');
    s('Mask', 'W_p = W ⊙ Π[a]', ['W', 'Π', 'a'], { 'W_p': [Wp, 'kernels with four weights each'] }, `energy kept: ${W.map((w, i) => n(100 * E[i][b[i]] / sum(w.map(v => v * v)), 0) + ' %').join(', ')}`);
    s('Reorder the kernels by pattern', 'π = argsort(a)', ['a'], { π: [o.map(v => v + 1), 'execution order: kernels with the same pattern run in one loop without branches', 'int32'] }, 'Fine-tuning with fixed masks follows.');
  }
});

add('actsp', {
  t: 'Activation sparsity: skip the inputs that are zero',
  task: 'A ReLU sets many activations to zero. A zero input makes a whole column of the next weight unnecessary. TEAL makes this happen in language models without ReLU, by dropping activations below a threshold.',
  ctl: [{ k: 'θ', label: 'Threshold θ', v: 0.3, o: [[0, '0 (only exact zeros)'], [0.3, '0.3'], [0.8, '0.8']] }],
  given: () => ({ x: [[0.9, -0.1, 0.0, 1.4, 0.25, -0.7], 'Activations entering a linear layer.', { d: 2 }], W: [[[0.5, 0.2, -0.3, 0.1, 0.4, 0.6], [-0.2, 0.7, 0.1, 0.3, -0.1, 0.2], [0.3, -0.4, 0.5, -0.6, 0.2, 0.1]], 'Weights: 3 outputs × 6 inputs.', { d: 1 }] }),
  run({ x, W }, c, s) {
    const m = x.map(v => Math.abs(v) > c.θ ? 1 : 0), id = m.map((v, i) => v ? i : -1).filter(v => v >= 0), xs = id.map(i => x[i]), Ws = W.map(r => id.map(i => r[i])), y = Ws.map(r => dot(r, xs)), yt = W.map(r => dot(r, x));
    s('Find the active inputs', 'm = [|x| > θ]', ['x'], { m: [m, '1 for inputs that count', 'bool'] }, `θ = ${c.θ}: ${sum(m)} of 6 active`);
    s('Gather', 'k = positions of m = 1,   x_s = x[k]', ['m', 'x'], { k: [id, 'column numbers', 'int32'], 'x_s': [xs, 'active activations', { d: 2 }] }, '');
    s('Load only those columns', 'W_s = W[:, k]', ['W', 'k'], { 'W_s': [Ws, 'weights that must be read from memory', { d: 1 }] }, `${Ws[0].length * 3} of 18 weights. On a phone, reading weights is what takes the time.`);
    s('Multiply', 'y = W_s x_s', ['W_s', 'x_s'], { y: [y, 'layer output'] }, '', (i, j) => `${Ws[j].map((w, q) => `(${N1(w)})(${N2(xs[q])})`).join(' + ')} = ${N3(y[j])}`);
    s('Compare', 'e = y − W x', ['y', 'W', 'x'], { e: [y.map((v, i) => v - yt[i]), 'error; exactly 0 if only true zeros were skipped'] }, '');
  }
});

add('dynsp', {
  t: 'Contextual sparsity: predict which neurons this token needs',
  task: 'Deja Vu trains a small low-rank predictor. From the input it guesses which neurons will be active, and only those rows of the large matrix are computed.',
  ctl: [{ k: 'k', label: 'Neurons to compute', v: 2, o: [[1, '1'], [2, '2'], [3, '3']] }],
  given: () => ({ x: [[1.0, -0.5, 0.8], 'Hidden state of one token.', { d: 1 }], U: [[[0.9, -0.4, 0.5], [-0.6, 0.3, 0.1], [0.2, 0.8, -0.3], [0.4, -0.7, 0.9], [-0.1, 0.2, -0.5]], 'Large weight into 5 neurons.', { d: 1 }], V: [[[0.5, 0.1], [0.3, -0.2], [-0.4, 0.6], [0.2, 0.7], [0.1, 0.3]], 'Weights out of the neurons.', { d: 1 }], P: [[[0.7, -0.4, 0.5]], 'Predictor, first factor (rank 1).', { d: 1 }], Q: [[[1.0], [-0.4], [-0.2], [1.1], [-0.5]], 'Predictor, second factor.', { d: 1 }] }),
  run({ x, U, V, P, Q }, c, s) {
    const z = P.map(r => dot(r, x)), p = Q.map(r => dot(r, z)), id = range(5).sort((a, b) => p[b] - p[a]).slice(0, c.k).sort((a, b) => a - b), h = id.map(i => Math.max(0, dot(U[i], x))), Vs = id.map(i => V[i]), y = T(Vs).map(r => dot(r, h)), hf = U.map(r => Math.max(0, dot(r, x))), yf = T(V).map(r => dot(r, hf));
    s('Ask the predictor', 'z = P x,   p = Q z', ['P', 'Q', 'x'], { z: [z, 'the input squeezed to one number'], p: [p, 'guessed activity of each neuron'] }, '3 + 5 multiplications instead of 15');
    s('Pick the neurons', 'k = top-k(p)', ['p'], { k: [id.map(i => i + 1), 'neurons to compute', 'int32'] }, '');
    s('Compute only those', 'h = ReLU(U[k] x)', ['U', 'k', 'x'], { h: [h, 'activations of the chosen neurons'] }, `true activations of all five: ${list(hf)}`, (i, j) => `ReLU(${U[id[j]].map((w, q) => `(${N1(w)})(${N1(x[q])})`).join(' + ')}) = ${N3(h[j])}`);
    s('Write the output', 'y = V[k]^T h', ['V', 'k', 'h'], { y: [y, 'output of the sparse layer'] }, '');
    s('Compare with the full layer', 'e = y − V^T ReLU(U x)', ['y', 'U', 'V', 'x'], { e: [y.map((v, i) => v - yf[i]), 'error of the prediction'] }, `full output: ${list(yf)}`);
  }
});

add('rigl', {
  t: 'RigL: sparse from the first step, with changing connections',
  task: 'The network never becomes dense. Every few hundred steps the weakest connections are dropped, and the same number is grown where the gradient is largest.',
  ctl: [{ k: 'k', label: 'Connections to exchange', v: 1, o: [[1, '1'], [2, '2']] }],
  given: () => ({ W: [[[0.7, 0, -0.05, 0], [0, 0.4, 0, 0.12], [-0.6, 0, 0, 0.3]], 'Sparse weights: 6 of 12 connections exist.', { d: 2 }], G: [[[0.1, -0.8, 0.2, 0.05], [0.6, 0.1, -0.2, 0.3], [0.1, 0.03, -0.4, 0.2]], 'Dense gradient, computed only at this step.', { d: 2 }] }),
  run({ W, G }, c, s) {
    const M = map(W, v => v ? 1 : 0), D = top(map(W, v => v ? -Math.abs(v) : -1e9), c.k), M1 = sub(M, D), Gr = top(map(G, (g, i, j) => M[i][j] ? -1 : Math.abs(g)), c.k), M2 = zip(M1, Gr, (a, b) => a + b);
    s('See which connections exist', 'M = [W ≠ 0]', ['W'], { M: [M, 'current mask', 'bool'] }, '');
    s('Drop the weakest', 'D = k smallest |W| with M = 1', ['W', 'M'], { D: [D, 'connections to remove', 'bool'] }, `k = ${c.k}`);
    s('Grow where the gradient is large', 'A = k largest |G| with M = 0', ['G', 'M'], { A: [Gr, 'connections to add', 'bool'] }, 'A missing connection has a gradient too: it says how much the loss would like it to exist.');
    s('Exchange', 'M ← M − D + A,   W ← W ⊙ M', ['M', 'D', 'A', 'W'], { M: [M2], W: [had(W, M1)] }, `still ${sum(M2)} connections. New ones start at 0, so the output does not jump.`);
    const W2 = zip(had(W, M1), had(G, M2), (w, g) => w - 0.3 * g); s('Go on training', 'W ← W − η · (G ⊙ M)', ['W', 'G', 'M'], { W: [W2, null, { d: 3 }] }, 'η = 0.3', (i, j) => M2[i][j] ? `${N2(had(W, M1)[i][j])} − 0.3 · (${N2(G[i][j])}) = ${N3(W2[i][j])}` : 'no connection');
  }
});

/* ------------------------------------------------------------------ low rank and sharing */
add('svd', {
  t: 'Truncated SVD: one large matrix becomes two thin ones',
  task: 'Every matrix is a sum of rank-1 layers, ordered by strength. Keeping the first r gives the closest matrix of rank r, and it can be stored as two thin factors. ASVD and SVD-LLM first scale the columns by the activations, so that the output error counts.',
  ctl: [{ k: 'r', label: 'Rank kept', v: 1, o: [[1, '1'], [2, '2'], [3, '3']] }, { k: 'a', label: 'Activation-aware', v: 0, o: [[0, 'No'], [1, 'Yes']] }],
  given: () => ({ W: [R.A, 'Four real output channels × four inputs.', {}], d: [[5.24, 5.35, 5.06, 4.16], 'Typical size (root mean square) of the four inputs.', { d: 2 }] }),
  run({ W, d }, c, s) {
    const D = c.a ? d : [1, 1, 1, 1], Ws = W.map(r => r.map((v, j) => v * D[j])), F = svd(Ws, 4), S = F.map(f => f.s), en = S.map((_, i) => sum(S.slice(0, i + 1).map(v => v * v)) / sum(S.map(v => v * v))), A = T(F.slice(0, c.r).map(f => f.u.map(v => v * f.s))), B = F.slice(0, c.r).map(f => f.v.map((v, j) => v / D[j])), Wr = mul(A, B), E = sub(Wr, W);
    s(c.a ? 'Scale the columns by the activations' : 'No scaling', 'W_s = W · diag(δ)', c.a ? ['W', 'd'] : ['W'], { 'W_s': [Ws, 'matrix to decompose'] }, c.a ? 'δ = d: errors behind loud inputs now weigh more.' : 'δ = 1: every weight counts the same.');
    s('Decompose', 'W_s = Σ_i σ_i · u_i v_i^T', ['W_s'], { U: [T(F.map(f => f.u)), 'left directions, one per column'], σ: [S, 'strength of each layer, largest first'], V: [T(F.map(f => f.v)), 'right directions, one per column'] }, '');
    s('Look at the energy', 'η_r = @{Σ_{i ≤ r} σ_i^2}{Σ_i σ_i^2}', ['σ'], { η: [en, 'share of ‖W_s‖^2 kept by the first r layers', { c: ['r = 1', 'r = 2', 'r = 3', 'r = 4'], hl: (i, j) => j === c.r - 1 }] }, `rank ${c.r} keeps ${N1(100 * en[c.r - 1])} %`);
    s('Build two thin factors', 'A = U_r · σ_r,   B = V_r^T · diag(δ)^{−1}', ['U', 'σ', 'V'], { A: [A, `4 × ${c.r}`], B: [B, `${c.r} × 4`] }, `${4 * c.r} + ${4 * c.r} = ${8 * c.r} numbers instead of 16. It pays only if r < m·n / (m + n) = 2.`);
    s('Multiply them back', 'W_r = A B,   E = W_r − W', ['A', 'B', 'W'], { 'W_r': [Wr, 'the approximation; in the network the two factors stay two layers'], E: [E, 'what is lost'] }, `weight error ${N4(sum(map(E, v => v * v)))},  error weighted by the inputs ${N3(sum(map(E, (v, i, j) => (v * d[j]) ** 2)))}`, (i, j) => `${A[i].map((v, k) => `(${N3(v)})(${N3(B[k][j])})`).join(' + ')} = ${N3(Wr[i][j])}`);
  }
});

add('tensordec', {
  t: 'Tucker and CP: a convolution becomes a chain of small ones',
  task: 'A 3 × 3 convolution can be written as a horizontal filter after a vertical one if its kernel has rank 1. Applied to real kernels, this shows how much a separable replacement loses.',
  ctl: [{ k: 'i', label: 'Kernel', v: 3, o: [[0, 'channel 28'], [2, 'channel 37'], [3, 'channel 31']] }, { k: 'r', label: 'Terms', v: 1, o: [[1, '1'], [2, '2']] }],
  given: c => ({ K: [range(3).map(i => R.K[c.i].slice(3 * i, 3 * i + 3)), 'One real 3 × 3 kernel of ResNet-18.', {}], X: [[[0.2, 0.5, 0.9], [0.1, 0.8, 1.0], [0.0, 0.4, 0.7]], 'A 3 × 3 image patch.', { d: 1 }] }),
  run({ K, X }, c, s) {
    const F = svd(K, 3), a = T(F.slice(0, c.r).map(f => f.u.map(v => v * f.s))), b = F.slice(0, c.r).map(f => f.v), Kh = mul(a, b), h = mul(X, T(b)), y = sum(had(h, a)), yt = sum(had(K, X)), en = sum(F.slice(0, c.r).map(f => f.s ** 2)) / sum(F.map(f => f.s ** 2));
    s('Split the kernel into rank-1 terms', 'K ≈ Σ_r a_r b_r^T', ['K'], { a: [a, 'vertical filters, one per column'], b: [b, 'horizontal filters, one per row'] }, `the ${c.r === 1 ? 'first term keeps' : 'first two terms keep'} ${N1(100 * en)} % of the energy`);
    s('What the factors stand for', 'K̂ = a b', ['a', 'b'], { 'K̂': [Kh, 'approximate kernel'] }, `largest error ${N3(amax(sub(Kh, K)))}`, (i, j) => `${N3(Kh[i][j])},  original ${N3(K[i][j])}`);
    s('First the horizontal filter', 'h = X b^T', ['X', 'b'], { h: [h, 'one value for each line of the patch'] }, '');
    s('Then the vertical filter', 'y = Σ a ⊙ h', ['a', 'h'], { y: [y, 'output of the two small convolutions'] }, `y = ${N3(y)};  the original kernel gives ${N3(yt)}`);
    const C = 64, r = 16, f = 9 * C * C, t = C * r + 9 * r * r + r * C; s('Tucker for a whole layer', '1 × 1 down,   3 × 3 on few channels,   1 × 1 up', [], { MACs: [[f, t], 'multiplications for each output pixel, 64 → 64 channels with rank 16', { ty: 'count', c: ['3 × 3 conv', 'Tucker'] }] }, `9 · 64 · 64 = ${f};   64 · 16 + 9 · 16 · 16 + 16 · 64 = ${t}`);
  }
});

add('lrquant', {
  t: 'Low rank plus quantization: a float path for the outliers',
  task: 'SVDQuant takes the strongest direction out of the weight and keeps it in 16 bits as a thin low-rank branch. What is left has a smaller range and survives 4 bits.',
  ctl: [{ k: 'b', label: 'Bits', v: 4, o: [[4, '4 bits'], [3, '3 bits']] }, { k: 'r', label: 'Rank of the branch', v: 1, o: [[0, '0 (none)'], [1, '1'], [2, '2']] }],
  given: () => ({ W: [R.A, 'Four real output channels × four inputs.', {}] }),
  run({ W }, c, s) {
    const F = svd(W, Math.max(c.r, 1)).slice(0, c.r), A = c.r ? T(F.map(f => f.u.map(v => v * Math.sqrt(f.s)))) : [[0], [0], [0], [0]], B = c.r ? F.map(f => f.v.map(v => v * Math.sqrt(f.s))) : [[0, 0, 0, 0]], Rr = sub(W, mul(A, B)), m = 2 ** (c.b - 1) - 1, S = amax(Rr) / m, S0 = amax(W) / m, q = sq(Rr, S, c.b), Wh = zip(map(q, v => v * S), mul(A, B), (a, b) => a + b);
    s('Take out the main directions', 'A, B = first singular directions of W', ['W'], { A: [A, 'left factor in 16 bits', { ty: 'fp16' }], B: [B, 'right factor in 16 bits', { ty: 'fp16' }] }, `rank ${c.r}`);
    s('Subtract them', 'R = W − A B', ['W', 'A', 'B'], { R: [Rr, 'residual to be quantized'] }, `largest value: ${N3(amax(W))} before, ${N3(amax(Rr))} after`);
    s('Quantize the residual', 's = @{max|R|}{2^{b−1} − 1},   q = round(@{R}{s})', ['R'], { s: [S, 'step size', { d: 4 }], q: [q, 'dense low-bit weights', 'int' + c.b] }, `without the branch the step would be ${N4(S0)}`, { q: (i, j) => `round(@{${N3(Rr[i][j])}}{${N4(S)}}) = ${n(q[i][j], 0)}` });
    s('Run both branches', 'Ŵ = s · q + A B', ['s', 'q', 'A', 'B'], { 'Ŵ': [Wh, 'effective weights'] }, 'In the network: y = s·q x + A (B x).');
    s('Compare', 'MSE = mean((Ŵ − W)^2)', ['Ŵ', 'W'], { MSE: [[mse(fq(W, S0, c.b), W), mse(Wh, W)], 'weight error', { d: 6, c: ['plain', 'with branch'] }] }, '');
  }
});

add('palett', {
  t: 'Palettization: a short list of values and an index for each weight',
  task: 'The weights are grouped by k-means. Each weight is replaced by the number of its group, and only the list of group centres is stored in full precision. Huffman coding then gives frequent indices shorter codes. The kernels are real ResNet-18 weights.',
  ctl: [{ k: 'k', label: 'Entries in the palette', v: 4, o: [[2, '2 (1 bit)'], [4, '4 (2 bits)'], [8, '8 (3 bits)']] }],
  given: () => ({ W: [R.K, 'Four real 3 × 3 kernels.', { ch: [3, 3], r: ['channel 28', 'channel 29', 'channel 37', 'channel 31'] }] }),
  run({ W }, c, s) {
    const f = flat(W), lo = Math.min(...f), hi = Math.max(...f), C0 = range(c.k).map(i => lo + (hi - lo) * (i + 0.5) / c.k), as = C => map(W, v => C.reduce((b, x, i) => Math.abs(x - v) < Math.abs(C[b] - v) ? i : b, 0)), up = (A, C) => C.map((x, k) => { const m = f.filter((_, i) => flat(A)[i] === k); return m.length ? mean(m) : x; }), dec = (A, C) => map(A, k => C[k]); let C = C0, A = as(C0); const A0 = A, C1 = up(A0, C0); C = C1; let t = 1; for (; t < 30; t++) { const A2 = as(C), C2 = up(A2, C); const same = C2.every((v, i) => Math.abs(v - C[i]) < 1e-12); A = A2; C = C2; if (same) break; }
    const cnt = range(c.k).map(k => flat(A).filter(v => v === k).length); let nodes = cnt.map((v, i) => ({ v, l: [i] })).filter(x => x.v > 0); const len = Array(c.k).fill(0); if (nodes.length === 1) len[nodes[0].l[0]] = 1; while (nodes.length > 1) { nodes.sort((a, b) => a.v - b.v); const [a, b, ...r] = nodes; a.l.concat(b.l).forEach(i => len[i]++); nodes = r.concat({ v: a.v + b.v, l: a.l.concat(b.l) }); } const tot = sum(cnt.map((v, i) => v * len[i])), bits = Math.log2(c.k);
    s('Start with evenly spaced centres', 'C_k = min W + (k + ½) · @{max W − min W}{K}', ['W'], { C: [C0, 'palette'] }, `range ${N3(lo)} to ${N3(hi)}`);
    s('Assign every weight to its nearest centre', 'q = argmin_k |W − C_k|', ['W', 'C'], { q: [A0, 'index of each weight', 'uint' + Math.max(2, bits)] }, '', (i, j) => `${N3(W[i][j])} is closest to the centre ${N3(C0[A0[i][j]])}, which is entry → ${A0[i][j]}`);
    s('Move every centre to the mean of its weights', 'C_k ← mean(W[q = k])', ['W', 'q', 'C'], { C: [C1] }, `MSE ${N5(mse(dec(A0, C0), W))} → ${N5(mse(dec(A0, C1), W))}`);
    s('Repeat until nothing moves', 'q ← argmin_k |W − C_k|,   C_k ← mean(W[q = k])', ['W', 'C'], { q: [A], C: [C] }, `${t + 1} rounds, MSE ${N5(mse(dec(A, C), W))}`);
    s('Decode by looking up', 'Ŵ = C[q]', ['C', 'q'], { 'Ŵ': [dec(A, C), 'weights in use'] }, `36 × ${bits} bits + ${c.k} × 32 bits = ${36 * bits + c.k * 32} bits, against 1,152. In a real layer the palette hardly counts.`, (i, j) => `C_{${A[i][j]}} = ${N3(C[A[i][j]])}`);
    s('Huffman: short codes for frequent indices', 'ℓ = code lengths from the counts of q', ['q'], { counts: [cnt, 'how often each index occurs', { ty: 'count' }], ℓ: [len, 'bits of each code word', 'int32'] }, `${tot} bits in total, ${N2(tot / 36)} for each weight instead of ${bits}`);
  }
});
})();
