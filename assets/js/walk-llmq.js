/* walk-llmq.js: quantization methods made for language models. Loaded by walk.js; the same file in every guide that uses it. */
(function () {
'use strict';
const WALK = typeof module !== 'undefined' && module.exports ? require('./walk.js') : window.WALK;
const { map, zip, flat, sum, mean, min, max, amax, mse, T, dot, mul, range, clip, rne, n, sg, list, norm, inv, sq, fq, hess, svd1, eye } = WALK.h, R = WALK.R18, add = WALK.add;
const I = b => 'int' + b, U = b => 'uint' + b, N1 = x => n(x, 1), N2 = x => n(x, 2), N3 = x => n(x, 3), N4 = x => n(x, 4), N5 = x => n(x, 5), qm = b => 2 ** (b - 1) - 1;
const BITS = (v, l) => ({ k: 'b', label: 'Bits', v, o: l.map(x => [x, x + ' bits']) }), sub = (A, B) => zip(A, B, (x, y) => x - y), sqn = A => sum(map(A, x => x * x));
const HD = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]].map(r => r.map(v => v / 2));
/* hidden states with one massive channel, used for the methods that deal with outliers */
const HS = [[0.4, -0.7, 9.6, 0.2], [-0.5, 0.3, -8.1, 0.6], [0.8, 0.1, 10.4, -0.4]], HW = [[0.31, -0.22, 0.08], [-0.17, 0.4, 0.26], [0.05, -0.03, 0.04], [0.28, 0.19, -0.35]];

add('gptq', {
  t: 'GPTQ: round one column, let the others absorb the error',
  task: 'Two rows of a layer, four columns. GPTQ goes through the columns in order. After a column is rounded, its error is spread over the columns that are still in floating point, in the proportions given by the inverse Hessian. Weights and inputs are real ResNet-18 numbers.',
  ctl: [BITS(3, [4, 3]), { k: 'd', label: 'Damping λ', v: 0.01, o: [[0.01, '1 %'], [0.1, '10 %'], [1, '100 %']] }],
  given: () => ({ W: [[R.A[1], R.A[3]], 'Two output channels × four inputs.', {}], X: [R.X, 'Eight calibration inputs.', {}] }),
  run({ W, X }, c, s) {
    const m = qm(c.b), H = hess(X, c.d), S = W.map(r => amax(r) / m), Q = (v, i) => S[i] * clip(rne(v / S[i]), -m, m), N = 4; let P = inv(H), V = W;
    s('Collect the Hessian', 'H = @{2}{N} X^T X + λ · mean(diag) · I', ['X'], { H: [H, 'second derivative of the layer’s output error; the same for every row of W', { d: 1 }] }, `damping ${c.d * 100} % of the mean diagonal`);
    s('Invert it', 'P = H^{−1}', ['H'], { P: [P, 'inverse Hessian. Real code keeps its Cholesky factor, which gives the same numbers'] }, '');
    s('Fix the grid of each row', 's_i = @{max|W_i|}{2^{b−1} − 1},   V = W', ['W'], { s: [S, 'one scale for each row', { d: 5 }], V: [V, 'working copy; columns turn from float to quantized one by one'] }, '', (i, j) => `@{${N3(amax(W[j]))}}{${m}} = ${N5(S[j])}`);
    for (let j = 0; j < N; j++) {
      const V0 = V, P0 = P, q = V.map((r, i) => Q(r[j], i)), e = V.map((r, i) => (r[j] - q[i]) / P0[j][j]);
      V = V.map((r, i) => r.map((v, k) => k < j ? v : k === j ? q[i] : v - e[i] * P0[j][k]));
      s(`Column ${j + 1}: round it${j < N - 1 ? ' and pass the error on' : ''}`, j < N - 1 ? 'e = @{V_{:j} − Q(V_{:j})}{P_{jj}},   V_{:k} ← V_{:k} − e · P_{jk}  for k > j' : 'V_{:j} ← s · clip(round(@{V_{:j}}{s}))', ['V', 'P', 's'], { e: [e, 'error of this column, one number for each row', { d: 4 }], V: [V, null, { hl: (i, k) => k <= j }] }, `framed columns are final.  Row 1: ${N3(V0[0][j])} → ${N3(q[0])}`, { e: (a, i) => `@{${N3(V0[i][j])} − (${N3(q[i])})}{${N4(P0[j][j])}} = ${N4(e[i])}`, V: (i, k) => k < j ? 'already final' : k === j ? `Q(${N3(V0[i][j])}) = ${N3(q[i])}` : `${N3(V0[i][k])} − (${N4(e[i])})(${N4(P0[j][k])}) = ${N3(V[i][k])}` });
      P = P0.map((r, a) => r.map((x, b) => a <= j || b <= j ? 0 : x - P0[a][j] * P0[j][b] / P0[j][j]));
      if (j < N - 2) s(`Remove column ${j + 1} from the inverse`, 'P ← P − @{P_{:j} P_{j:}}{P_{jj}}', ['P'], { P: [P] }, 'What is left is the inverse Hessian of the remaining columns.');
    }
    const loss = D => { const E = sub(D, W); return E.map(r => 0.5 * dot(H.map(h => dot(h, r)), r)); }, D0 = W.map((r, i) => r.map(v => Q(v, i))), a = loss(D0), b = loss(V);
    s('Read off the integers', 'q = V / s', ['V', 's'], { q: [V.map((r, i) => r.map(v => rne(v / S[i]))), 'stored integers; framed cells differ from plain rounding', { ty: I(c.b), hl: (i, j) => Math.abs(V[i][j] - D0[i][j]) > 1e-9 }] }, '');
    s('Compare with plain rounding', 'L_{GPTQ} = ½ diag((V − W) H (V − W)^T)', ['V', 'W', 'H'], { 'L_{plain}': [a, 'output error of each row, rounding to nearest', { d: 4 }], 'L_{GPTQ}': [b, 'output error of each row after GPTQ', { d: 4 }] }, `sum: ${N4(sum(a))} against ${N4(sum(b))}`);
  },
  note: 'Single weights may end up further from their original values than with plain rounding, while the output ends up closer. The gain is largest when the inputs are correlated and the bits are few; at 4 bits the first of these rows comes out the same either way.'
});

add('gptaq', {
  t: 'GPTAQ: aim at the output of the original model',
  task: 'By the time a deep layer is quantized, its input already carries the errors of the layers before. GPTQ matches the output for that damaged input. GPTAQ matches the output that the float model produced from the clean input.',
  given: () => ({ W: [[[0.62, -0.35], [0.2, 0.81]], 'Weights: 2 outputs × 2 inputs.', { d: 2 }], X: [[[1.0, 0.2], [0.4, 1.1], [0.9, 0.7]], 'Clean inputs from the float model, one per row.', { d: 1 }], 'X̂': [[[0.8, 0.3], [0.3, 1.0], [0.7, 0.8]], 'Inputs from the model whose earlier layers are already quantized.', { d: 1 }] }),
  run({ W, X, 'X̂': Xh }, c, s) {
    const Y = mul(X, T(W)), Yg = mul(Xh, T(W)), H = map(mul(T(Xh), Xh), (v, i, j) => v + (i === j ? 0.01 : 0)), Wt = T(mul(inv(H), mul(T(Xh), Y))), S = 1 / 7, q = V => map(V, v => S * clip(rne(v / S), -7, 7)), e = V => mse(mul(Xh, T(V)), Y);
    s('Two possible targets', 'Y = X W^T,   Y_g = X̂ W^T', ['X', 'X̂', 'W'], { Y: [Y, 'output of the float model: the target of GPTAQ'], 'Y_g': [Yg, 'output for the damaged input: the target of GPTQ'] }, `they differ by ${N4(Math.sqrt(mse(Y, Yg)))} (root mean square)`);
    s('Hessian from the inputs the layer will really get', 'H = X̂^T X̂ + λI', ['X̂'], { H: [H, 'curvature of the output error'] }, '');
    s('Move the weights to the asymmetric optimum', 'W* = (H^{−1} X̂^T Y)^T', ['H', 'X̂', 'Y'], { 'W*': [Wt, 'float weights that map the damaged input to the clean output'] }, 'GPTAQ reaches the same point step by step inside its column loop, from the statistics X^T X̂ and X̂^T X̂.', (i, j) => `W + shift = ${N2(W[i][j])} + (${N3(Wt[i][j] - W[i][j])}) = ${N3(Wt[i][j])}`);
    s('Quantize', 'Ŵ = s · round(@{W*}{s})', ['W*'], { 'Ŵ': [q(Wt), 'quantized weights, before error compensation'] }, 's = 1/7, 4 bits. The real method adds the compensation of GPTQ here.');
    s('Compare against the clean output', 'mean((X̂ Ŵ^T − Y)^2)', ['X̂', 'Ŵ', 'Y', 'W'], { errors: [[e(W), e(q(W)), e(Wt), e(q(Wt))], 'distance from the output of the float model', { d: 5, c: ['W', 'Q(W)', 'W*', 'Q(W*)'] }] }, 'Even the float W is wrong here, because its input has changed. The moved weights undo a part of the damage.');
  }
});

add('awq', {
  t: 'AWQ: scale up the columns that see large activations',
  task: 'The error of a layer output is weight error times activation. Columns with large activations are multiplied by a factor before rounding and divided by it afterwards, which shrinks their error. The strength α is found by a small search.',
  ctl: [BITS(3, [4, 3])],
  given: () => ({ W: [[[0.11, 0.62, -0.34, 0.48], [-0.09, -0.41, 0.7, 0.22]], 'Weights: 2 outputs × 4 input channels.', { d: 2 }], X: [[[8.4, 0.5, -0.3, 0.9], [-7.2, 0.4, 0.8, -0.6], [9.1, -0.7, 0.2, 0.5]], 'Calibration activations: 3 tokens × 4 channels. Channel 1 is salient.', { d: 1 }] }),
  run({ W, X }, c, s) {
    const a = T(X).map(r => mean(r.map(Math.abs))), g = a.map(v => v / Math.max(...a)), Y = mul(X, T(W)), Q = V => V.map(r => fq([r], amax(r) / qm(c.b), c.b)[0]), al = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1], sf = al.map(p => { const v = a.map(x => x ** p), m = Math.sqrt(Math.max(...v) * Math.min(...v)); return v.map(x => x / m); }), run = S => Q(W.map(r => r.map((v, j) => v * S[j]))).map(r => r.map((v, j) => v / S[j])), er = sf.map(S => mse(mul(X, T(run(S))), Y)), k = er.indexOf(Math.min(...er)), S = sf[k], W2 = W.map(r => r.map((v, j) => v * S[j])), q2 = W2.map(r => sq([r], amax(r) / qm(c.b), c.b)[0]), D = run(S);
    s('Measure how large each channel is', 'a_j = mean_t |X_{tj}|', ['X'], { a: [a, 'mean activation magnitude of each input channel'] }, '', (i, j) => `mean(${T(X)[j].map(v => N1(Math.abs(v))).join(', ')}) = ${N3(a[j])}`);
    s('Record the target output', 'Y = X W^T', ['X', 'W'], { Y: [Y, 'float output'] }, '');
    s('Build candidate factors', 's(α) = a^{α},   normalised,   α in {0, 0.1, … 1}', ['a'], { 's(α)': [sf, 'one row for each α; α = 0 means no scaling', { r: al.map(N1), d: 2 }] }, 'Larger α protects the salient channel more, and gives the others less of the grid.');
    s('Quantize with each candidate and compare the output', 'e = mean((X · (Q(W · s(α)) / s(α))^T − Y)^2)', ['X', 'W', 's(α)', 'Y'], { e: [er, 'output error for each α; the framed one is chosen', { d: 4, c: al.map(N1), hl: (i, j) => j === k }] }, `no scaling: ${N4(er[0])};  best α = ${al[k]}: ${N4(er[k])}`);
    s('Scale and quantize the weights', "s = s(α*),   W' = W · s,   q = round(@{W'}{Δ})", ['W', 's(α)', 'e'], { s: [S, 'chosen factors'], "W'": [W2, 'scaled weights'], q: [q2, 'stored integers', I(c.b)] }, `α = ${al[k]}`, { "W'": (i, j) => `${N2(W[i][j])} · ${N3(S[j])} = ${N3(W2[i][j])}` });
    s('Undo the scale on the activation side', 'Ŵ = @{Δ · q}{s},   E_W = Ŵ − W', ['q', 's', 'W'], { 'Ŵ': [D, 'effective weights'], 'E_W': [sub(D, W), 'weight error: small in column 1, larger where activations are small'] }, 'x / s costs nothing at run time: it is merged into the weights of the layer or norm before.', { 'E_W': (i, j) => `${N3(D[i][j])} − (${N2(W[i][j])}) = ${N3(D[i][j] - W[i][j])}` });
  }
});

add('hqq', {
  t: 'HQQ: a robust fit without calibration data',
  task: 'HQQ quantizes a weight from its own values only. It splits the error into a sparse part, which may stay large, and a dense part, which the zero-point should minimise. Two closed-form steps alternate.',
  ctl: [BITS(2, [4, 3, 2]), { k: 'it', label: 'Rounds', v: 10, o: [[1, '1'], [3, '3'], [10, '10']] }],
  given: () => ({ w: [[0.12, -0.08, 0.31, 1.9, -0.22, 0.05, 0.18, -0.15], 'One group of weights, with an outlier.', { d: 2 }] }),
  run({ w }, c, s) {
    const qx = 2 ** c.b - 1, lo = Math.min(...w), S = (Math.max(...w) - lo) / qx, z0 = -lo / S, Q = z => w.map(v => clip(rne(v / S + z), 0, qx)), D = (q, z) => q.map(v => S * (v - z)), be = 5, p = 0.7, shr = r => Math.sign(r) * Math.max(Math.abs(r) - Math.max(Math.abs(r), 1e-6) ** (p - 1) / be, 0), err = r => mean(r.map(v => v * v));
    let z = z0, q = Q(z), r0 = w.map((v, i) => v - D(q, z)[i]), u, zs = [z]; const qs = q;
    s('Start from min–max', 's = @{max w − min w}{2^b − 1},   z = −@{min w}{s},   q = clip(round(@{w}{s} + z))', ['w'], { s: [S, 'step size, fixed', { d: 4 }], z: [z0, 'zero-point; here it may be a fraction', { d: 4 }], q: [q, 'codes', U(c.b)] }, `s = ${N4(S)},  z = ${N4(z0)}`);
    s('Compute the residual', 'r = w − s(q − z)', ['w', 'q', 's', 'z'], { r: [r0, 'quantization error of each weight'] }, `mean squared error ${N5(err(r0))}`, (i, j) => `${N2(w[j])} − (${N3(D(q, z)[j])}) = ${N3(r0[j])}`);
    const hist = [err(r0)]; let first; for (let t = 0; t < c.it; t++) { const r = w.map((v, i) => v - S * (q[i] - z)); u = r.map(shr); if (!t) first = u; z = mean(q.map((k, i) => k - (w[i] - u[i]) / S)); q = Q(z); zs.push(z); hist.push(err(w.map((v, i) => v - S * (q[i] - z)))); }
    s('Pull out the sparse part', 'u = sign(r) · max(|r| − @{|r|^{p−1}}{β}, 0),   p = 0.7', ['r'], { u: [first, 'errors that are allowed to stay. Small residuals become 0'] }, `β = ${be}`);
    s('Fit the zero-point to the rest', 'z ← mean(q − @{w − u}{s})', ['q', 'w', 'u', 's'], { z: [zs[1]] }, `z moves from ${N4(z0)} to ${N4(zs[1])}`);
    s('Repeat', 'q = clip(round(@{w}{s} + z)),   then r, u and z again', ['w', 's', 'z'], { z: [z], q: [q] }, `${c.it} round${c.it > 1 ? 's' : ''}.  z over time: ${zs.map(N3).join(', ')}`);
    s('Compare', 'MSE = mean((w − s(q − z))^2)', ['w', 'q', 's', 'z'], { 'ŵ': [D(q, z), 'final weights'], errors: [[hist[0], hist[hist.length - 1]], 'mean squared error of the group', { d: 5, c: ['min–max', 'HQQ'] }] }, 'No text was needed. That is why HQQ takes minutes even for large models.');
  }
});

add('spqr', {
  t: 'SpQR and SqueezeLLM: keep the few sensitive weights exact',
  task: 'A small share of the weights causes most of the damage. They are stored in 16 bits as a sparse matrix, and everything else is quantized with a scale that no longer has to reach them.',
  ctl: [BITS(3, [4, 3]), { k: 'k', label: 'Weights kept exact', v: 2, o: [[0, '0'], [1, '1'], [2, '2'], [4, '4']] }],
  given: () => ({ W: [[[0.21, -0.34, 1.82, 0.09], [-0.12, 0.44, 0.27, -0.38], [0.3, -2.1, 0.16, -0.05]], 'Weights: 3 outputs × 4 inputs.', { d: 2 }], h: [[1.2, 3.4, 2.1, 0.6], 'Mean squared activation of each input, the diagonal of the Hessian.', { d: 1 }] }),
  run({ W, h }, c, s) {
    const m = qm(c.b), S0 = amax(W) / m, D0 = fq(W, S0, c.b), sc = map(W, (v, i, j) => h[j] * v * v), od = flat(sc).map((v, k) => [v, k]).sort((a, b) => b[0] - a[0]).slice(0, c.k).map(v => v[1]), M = map(W, (v, i, j) => od.includes(i * 4 + j) ? 1 : 0);
    const B = map(W, (v, i, j) => M[i][j] ? 0 : v), S = amax(B) / m, q = sq(B, S, c.b), D = map(q, (v, i, j) => M[i][j] ? W[i][j] : v * S), wl = A => sum(map(sub(A, W), (e, i, j) => e * e * h[j]));
    s('Score every weight', 'c_{ij} = h_j · W_{ij}^2', ['W', 'h'], { c: [sc, 'sensitivity: large weights that see large activations', { d: 3 }] }, 'SqueezeLLM combines the size of a weight with its Fisher information; SpQR measures how much the error of a group falls when the weight leaves it.', (i, j) => `${N1(h[j])} · (${N2(W[i][j])})^2 = ${N3(sc[i][j])}`);
    s('Take out the top weights', 'M = top-k(c)', ['c'], { M: [M, '1 for weights that are stored exactly', 'bool'] }, `k = ${c.k}`);
    s('Store them as a sparse matrix', 'S_p = (row, column, W[M = 1])', ['M', 'W'], c.k ? { 'S_p': [od.map(k => [Math.floor(k / 4), k % 4, flat(W)[k]]), 'coordinates and value of each exact weight', { d: 2, c: ['row', 'column', 'value'] }] } : { 'S_p': [0, 'empty', 'int32'] }, `${c.k} × (16-bit value + 16-bit column index), plus row pointers`);
    s('Quantize the rest', 's = @{max|W ⊙ (1 − M)|}{2^{b−1} − 1},   q = round(@{W ⊙ (1 − M)}{s})', ['W', 'M'], { s: [S, 'step size without the outliers', { d: 4 }], q: [q, 'dense integers', I(c.b)] }, `s = ${N4(S)}, against ${N4(S0)} with every weight on the grid`, { q: (i, j) => `round(@{${N2(B[i][j])}}{${N4(S)}}) = ${n(q[i][j], 0)}` });
    s('Put both together', 'Ŵ = s · q + S_p', ['s', 'q', 'S_p'], { 'Ŵ': [D, 'effective weights', { hl: (i, j) => M[i][j] === 1 }] }, 'At run time a dense product and a sparse product are added.');
    s('Compare', 'Σ_{ij} h_j (Ŵ − W)_{ij}^2', ['Ŵ', 'W', 'h'], { errors: [[wl(D0), wl(D)], 'weighted error', { d: 4, c: ['all on the grid', 'dense + sparse'] }] }, `${N2((12 * c.b + c.k * 32) / 12)} bits per weight on this small matrix. At 1 % outliers the extra cost is about 0.3 bits.`);
  }
});

add('quip', {
  t: 'QuIP# and QTIP: mix the weights, then round them in groups',
  task: 'A random orthogonal matrix makes all weights similar in size and nearly Gaussian. Groups of them are then rounded together to the nearest point of a dense lattice. QuIP# uses the 8-dimensional E8 lattice; here its little sister D4 rounds groups of four.',
  ctl: [{ k: 's', label: 'Lattice spacing', v: 0.5, o: [[0.25, '0.25'], [0.5, '0.5'], [1, '1.0']] }],
  given: () => ({ W: [[[0.1, 2.4, -0.2, 0.05], [-0.15, 0.3, 0.08, -1.3]], 'Two groups of four weights with outliers.', { d: 2 }], σ: [[1, -1, -1, 1], 'Random signs, stored as a seed.', { ty: 'int8', fix: 1 }] }),
  run({ W, σ }, c, s) {
    const V = mul(W.map(r => r.map((v, j) => v * σ[j])), HD), D4 = r => { const k = r.map(v => rne(v / c.s)); if (sum(k) % 2) { const d = r.map((v, i) => v / c.s - k[i]); const j = d.reduce((a, v, i) => Math.abs(v) > Math.abs(d[a]) ? i : a, 0); k[j] += d[j] >= 0 ? 1 : -1; } return k; }, K = V.map(D4), Vh = map(K, v => v * c.s), Wh = mul(Vh, HD).map(r => r.map((v, j) => v * σ[j])), pk = A => amax(A) / Math.sqrt(mean(map(A, x => x * x)));
    s('Flip random signs and apply a Hadamard transform', 'V = (W ⊙ σ) H,   H = ½ [±1]', ['W', 'σ'], { V: [V, 'mixed weights: every entry is a signed average of the row'] }, `peak divided by root mean square: ${N2(pk(W))} before, ${N2(pk(V))} after`, (i, j) => `½ (${W[i].map((v, k) => sg(v * σ[k] * 2 * HD[k][j], 2)).join(' ')}) = ${N3(V[i][j])}`);
    s('Round to integers', 'k_0 = round(@{V}{s})', ['V'], { 'k_0': [map(V, v => rne(v / c.s)), 'nearest point of the ordinary cubic lattice', 'int32'] }, `s = ${c.s}`);
    s('Repair the parity', 'k = k_0,   but in a row with an odd sum, move the worst-rounded entry to its other neighbour', ['V', 'k_0'], { k: [K, 'nearest point of D4: all integer points with an even sum', { ty: 'int32', hl: (i, j) => K[i][j] !== rne(V[i][j] / c.s) }] }, 'Half of the points are left out, which saves one bit for each group. The points that remain are packed more evenly than a cube.', (i, j) => `row sum ${n(sum(K[i]), 0)} is even`);
    s('Look up the code word', 'c = index of k in the codebook', ['k'], { c: [K.map(r => r.map(v => n(v, 0)).join(' ')), 'each group is stored as one index. E8 with 2^{16} entries gives 2 bits per weight', { ty: 'code' }] }, '');
    s('Decode and undo the mixing', 'Ŵ = (s · k) H ⊙ σ', ['k', 'σ'], { 'Ŵ': [Wh, 'approximate weights'] }, `MSE ${N5(mse(Wh, W))}. An orthogonal transform keeps the squared error the same.`, (i, j) => `error ${N3(Wh[i][j] - W[i][j])}`);
  },
  note: 'H and the signs also appear at inference, on the input and output of the layer. A fast Hadamard transform does that with n·log n additions. QTIP replaces the lattice by a trellis code.'
});

add('aqlm', {
  t: 'AQLM: a group of weights as a sum of code words',
  task: 'Additive quantization stores several small indices for each group of weights. Each index picks a vector from its own codebook, and the vectors are added. Codebooks and choices are improved in turn.',
  given: () => ({ W: [[[0.9, 0.2], [-0.7, 0.6], [0.3, -0.8], [1.1, 0.5], [-0.4, 0.9], [0.1, -0.5]], 'Six groups of two weights.', { d: 1 }], 'C_1': [[[0.8, 0.2], [-0.5, 0.7]], 'First codebook, two entries.', { d: 2 }], 'C_2': [[[0.2, 0.2], [-0.3, -0.8]], 'Second codebook, two entries.', { d: 2 }] }),
  run({ W, 'C_1': A, 'C_2': B }, c, s) {
    const all = (A, B) => W.map(w => [0, 1].flatMap(i => [0, 1].map(j => ({ i, j, e: (w[0] - A[i][0] - B[j][0]) ** 2 + (w[1] - A[i][1] - B[j][1]) ** 2 })))), pick = (A, B) => all(A, B).map(o => o.reduce((a, b) => b.e < a.e ? b : a)), p = pick(A, B), E = all(A, B).map(o => o.map(v => v.e)), rec = (p, A, B) => p.map(k => [A[k.i][0] + B[k.j][0], A[k.i][1] + B[k.j][1]]);
    s('Try every combination', 'E_{g,(i,j)} = ‖W_g − C_1[i] − C_2[j]‖^2', ['W', 'C_1', 'C_2'], { E: [E, 'error of the 2 × 2 combinations, for each group; the framed one is best', { c: ['0,0', '0,1', '1,0', '1,1'], hl: (g, k) => k === p[g].i * 2 + p[g].j }] }, 'Real codebooks have 256 entries, so a beam search replaces the full table.', (g, k) => `‖(${W[g].map(N1).join(', ')}) − C_1[${k >> 1}] − C_2[${k & 1}]‖^2 = ${N3(E[g][k])}`);
    s('Keep the best indices', 'b = argmin_{(i,j)} E', ['E'], { b: [p.map(k => [k.i, k.j]), 'stored codes: one index for each codebook', { ty: 'bit', c: ['i', 'j'] }] }, '');
    const M = p.map(k => [k.i === 0, k.i === 1, k.j === 0, k.j === 1].map(Number)), G = map(mul(T(M), M), (v, i, j) => v + (i === j ? 1e-3 : 0)), Cn = mul(inv(G), mul(T(M), W)), A2 = Cn.slice(0, 2), B2 = Cn.slice(2);
    s('Refit the codebooks', 'C_1, C_2 = argmin Σ_g ‖W − C_1[b_1] − C_2[b_2]‖^2', ['W', 'b'], { 'C_1': [A2], 'C_2': [B2] }, 'With the indices fixed this is a least-squares problem. AQLM measures the error through the calibration Hessian; PV-tuning trains against the loss of the model.');
    const p2 = pick(A2, B2), e1 = sum(p.map(k => k.e)), e2 = sum(p2.map(k => k.e));
    s('Choose again', 'repeat until nothing changes', ['W', 'C_1', 'C_2'], { b: [p2.map(k => [k.i, k.j])] }, `total error: ${N4(e1)} at first, ${N4(e2)} after one round`);
    s('Decode', 'Ŵ_g = C_1[i_g] + C_2[j_g]', ['b', 'C_1', 'C_2'], { 'Ŵ': [rec(p2, A2, B2), 'weights in use'] }, 'With 8 weights in a group and two 8-bit indices, the codes cost 2 bits per weight.', (g, k) => `${N3(A2[p2[g].i][k])} ${sg(B2[p2[g].j][k], 3)} = ${N3(rec(p2, A2, B2)[g][k])}`);
  }
});

add('gguf', {
  t: 'GGUF Q4_K: scales that are quantized themselves',
  task: 'A K-quant puts small blocks into a super-block. Each small block has a scale and a minimum, and those are stored in 6 bits against two FP16 numbers of the super-block. Here 2 blocks of 8 weights stand in for the 8 blocks of 32.',
  ctl: [{ k: 'im', label: 'Importance matrix', v: 0, o: [[0, 'None'], [1, 'From calibration text']] }],
  given: () => ({ W: [[[0.12, -0.31, 0.44, 0.05, -0.18, 0.27, 0.6, -0.09], [0.02, 0.07, -0.04, 0.11, 0.09, -0.02, 0.05, 0.13]], 'Weights: two blocks.', { d: 2, r: ['block 1', 'block 2'] }], I: [[[9, 1, 1, 2, 1, 6, 1, 1], [1, 5, 1, 1, 3, 1, 1, 1]], 'Mean squared activation behind each weight.', { d: 0 }] }),
  run({ W, I: im }, c, s) {
    const wt = W.map((r, i) => r.map((v, j) => c.im ? im[i][j] : 1)), fit = (r, w) => { const mn = Math.min(0, ...r), mx = Math.max(...r); let b = null; for (let k = 0; k <= 20; k++) { const S = (mx - mn) / (15 * (1 + (k - 6) * 0.015)), q = r.map(v => clip(rne((v - mn) / S), 0, 15)); const sw = sum(w), sq1 = sum(q.map((v, i) => w[i] * v)), sqq = sum(q.map((v, i) => w[i] * v * v)), sx = sum(r.map((v, i) => w[i] * v)), sxq = sum(r.map((v, i) => w[i] * v * q[i])), D = sw * sqq - sq1 * sq1; if (D <= 0) continue; let S2 = (sw * sxq - sx * sq1) / D, m2 = (sqq * sx - sq1 * sxq) / D; if (m2 > 0) { m2 = 0; S2 = sxq / sqq; } const e = sum(q.map((v, i) => w[i] * (S2 * v + m2 - r[i]) ** 2)); if (!b || e < b.e) b = { S: S2, m: -m2, e, q }; } return b; };
    const F = W.map((r, i) => fit(r, wt[i])), ms = Math.max(...F.map(f => f.S)), mm = Math.max(...F.map(f => f.m)), ds = fp(ms / 63), dm = fp(mm / 63), ls = F.map(f => clip(rne(f.S / ds), 0, 63)), lm = F.map(f => dm ? clip(rne(f.m / dm), 0, 63) : 0), S2 = ls.map(v => v * ds), M2 = lm.map(v => v * dm), Q = W.map((r, i) => r.map(v => clip(rne((v + M2[i]) / S2[i]), 0, 15))), D = Q.map((r, i) => r.map(v => v * S2[i] - M2[i]));
    function fp(x) { return WALK.h.fp16(x); }
    s('Fit scale and minimum of each block', 's, m = argmin Σ_i I_i · (s · q_i − m − W_i)^2,   q_i = clip(round((W_i + m) / s), 0, 15)', c.im ? ['W', 'I'] : ['W'], { s: [F.map(f => f.S), 'float scale of each block', { d: 5 }], m: [F.map(f => f.m), 'float minimum of each block, stored as a positive number', { d: 5 }] }, `${c.im ? 'Each error counts as often as its importance says.' : 'Without an importance matrix, llama.cpp weights errors by the size of the weight; here they all count the same.'} About 20 starting scales are tried, each followed by a least-squares fit.`);
    s('Scales of the scales', 'd_s = fp16(@{max_b s_b}{63}),   d_m = fp16(@{max_b m_b}{63})', ['s', 'm'], { 'd_s': [ds, 'super-block scale for the scales', { ty: 'fp16', d: 7 }], 'd_m': [dm, 'super-block scale for the minimums', { ty: 'fp16', d: 7 }] }, `@{${N5(ms)}}{63} = ${n(ds, 7)}`);
    s('Store the block scales in 6 bits', 'l_s = round(@{s}{d_s}),   l_m = round(@{m}{d_m})', ['s', 'm', 'd_s', 'd_m'], { 'l_s': [ls, '6-bit scale of each block', U(6)], 'l_m': [lm, '6-bit minimum of each block', U(6)] }, '', { 'l_s': (i, j) => `round(@{${N5(F[j].S)}}{${n(ds, 7)}}) = ${ls[j]}`, 'l_m': (i, j) => dm ? `round(@{${N5(F[j].m)}}{${n(dm, 7)}}) = ${lm[j]}` : '0' });
    s('Quantize the weights again with the stored scales', 'q = clip(round(@{w + d_m l_m}{d_s l_s}), 0, 15)', ['W', 'l_s', 'l_m', 'd_s', 'd_m'], { q: [Q, 'the 4-bit codes in the file', U(4)] }, 'This second pass matters: the codes must fit the scales that the reader will use.', (i, j) => `round(@{${N2(W[i][j])} + ${N4(M2[i])}}{${N5(S2[i])}}) = ${Q[i][j]}`);
    s('Decode', 'ŵ = d_s l_s · q − d_m l_m', ['q', 'l_s', 'l_m', 'd_s', 'd_m'], { 'ŵ': [D, 'weights during inference'] }, `MSE of each block: ${W.map((r, i) => n(mse(r, D[i]), 7)).join(', ')}${c.im ? '' : ''}`, (i, j) => `${N5(S2[i])} · ${Q[i][j]} − ${N4(M2[i])} = ${N3(D[i][j])}`);
    s('Count the bits of the real format', '@{256 · 4 + 8 · (6 + 6) + 2 · 16}{256}', [], { bpw: [(256 * 4 + 96 + 32) / 256, 'bits per weight of Q4_K', { d: 2 }] }, '1,024 bits of codes, 96 bits of block scales, 32 bits of super-block scales: 144 bytes for 256 weights');
  }
});

add('autoround', {
  t: 'AutoRound: learn the rounding with the sign of the gradient',
  task: 'Every weight gets a small trainable offset v between −0.5 and 0.5 that is added before rounding. The offsets are trained for a few hundred steps with SignSGD so that the output of the block stays the same.',
  ctl: [BITS(3, [4, 3]), { k: 'it', label: 'Steps', v: 200, o: [[1, '1'], [50, '50'], [200, '200']] }],
  given: () => ({ W: [[R.A[0], R.A[1]], 'Two real weight rows.', {}], X: [R.X.slice(0, 6), 'Six inputs.', {}] }),
  run({ W, X }, c, s) {
    const m = qm(c.b), S = W.map(r => amax(r) / m), Y = mul(X, T(W)), qf = V => W.map((r, i) => r.map((w, j) => clip(rne(w / S[i] + V[i][j]), -m, m))), D = V => qf(V).map((r, i) => r.map(q => q * S[i])), L = V => mse(mul(X, T(D(V))), Y), gr = V => mul(T(sub(mul(X, T(D(V))), Y)), X).map((r, i) => r.map(g => 2 * g * S[i] / flat(Y).length)), V0 = map(W, () => 0), G0 = gr(V0); let V = V0, best = { L: L(V0), V: V0 };
    s('Record the float output', 'Y = X W^T', ['X', 'W'], { Y: [Y, 'target', { d: 2 }] }, '');
    s('Start with plain rounding', 's = @{max|W_i|}{q_{max}},   V = 0,   q = clip(round(@{W}{s} + V))', ['W'], { s: [S, 'step of each row', { d: 4 }], V: [V0, 'trainable offsets', {}], q: [qf(V0), 'codes', I(c.b)] }, `output error ${N4(L(V0))}`, { q: (i, j) => `round(${N3(W[i][j] / S[i])} + 0) = ${n(qf(V0)[i][j], 0)}` });
    s('Gradient, straight through the rounding', 'G = @{∂L}{∂V}', ['X', 'Y', 'q', 's'], { G: [G0, 'which way each offset should move'] }, 'Only the sign is used. That bounds how far an offset can travel in a given number of steps.');
    for (let t = 0; t < c.it; t++) { const lr = (1 / c.it) * (1 - t / c.it) + 0.002, G = gr(V); V = zip(V, G, (v, g) => clip(v - lr * Math.sign(g), -0.5, 0.5)); const l = L(V); if (l < best.L) best = { L: l, V }; }
    const q0 = qf(V0), q1 = qf(best.V);
    s('SignSGD', 'V ← clip(V − η · sign(G), −0.5, 0.5),   η falls to 0', ['V', 'G'], { V: [best.V] }, `the best offsets of ${c.it} step${c.it > 1 ? 's' : ''} are kept`);
    s('Round with the learned offsets', 'q = clip(round(@{W}{s} + V))', ['W', 's', 'V'], { q: [q1, null, { ty: I(c.b), hl: (i, j) => q1[i][j] !== q0[i][j] }] }, `framed codes changed. Output error ${N4(best.L)}, from ${N4(L(V0))}`, (i, j) => `round(${N3(W[i][j] / S[i])} ${sg(best.V[i][j], 3)}) = ${n(q1[i][j], 0)}`);
    s('What is stored', 'Ŵ = s · q', ['q', 's'], { 'Ŵ': [D(best.V), 'the offsets are thrown away; the format is an ordinary int4 checkpoint'] }, 'AutoRound also trains the ends of the range in the same way.');
  }
});

add('exl', {
  t: 'EXL2 and EXL3: any average bit-rate',
  task: 'Each layer is measured at several bit-widths first. An optimizer then hands out bits so that the average hits a target such as 4.25 while the total error is as small as possible.',
  ctl: [{ k: 't', label: 'Target bits per weight', v: 4.25, o: [[3, '3.0'], [4.25, '4.25'], [5, '5.0'], [6, '6.0']] }],
  given: () => ({ N: [[4, 8, 8, 16], 'Weights in each layer, in millions.', { ty: 'count', c: ['attn 1', 'mlp 1', 'attn 2', 'mlp 2'] }], e: [[[2.1, 0.62, 0.17, 0.05], [3.8, 1.1, 0.3, 0.08], [1.2, 0.33, 0.09, 0.02], [2.6, 0.74, 0.2, 0.05]], 'Measured output error of each layer at 3, 4, 5 and 6 bits (example figures).', { d: 2, r: ['attn 1', 'mlp 1', 'attn 2', 'mlp 2'], c: ['3 bit', '4 bit', '5 bit', '6 bit'] }] }),
  run({ N, e }, c, s) {
    const bs = [3, 4, 5, 6], nm = ['attn 1', 'mlp 1', 'attn 2', 'mlp 2'], gain = e.map((r, i) => [1, 2, 3].map(k => (r[k - 1] - r[k]) / N[i])), tot = sum(N); let p = N.map(() => 0), used = 3 * tot, st = 0; const B = c.t * tot, log = [];
    s('Work out what one more bit buys', 'g_{l,b} = @{e_{l,b} − e_{l,b+1}}{N_l}', ['e', 'N'], { g: [gain, 'error removed for each extra megabit', { d: 4, r: nm, c: ['3 → 4', '4 → 5', '5 → 6'] }] }, '', (i, j) => `@{${N2(e[i][j])} − ${N2(e[i][j + 1])}}{${N[i]}} = ${N4(gain[i][j])}`);
    s('Start everything at the lowest width', 'b = 3 for every layer,   B = target · Σ N', ['N'], { b: [p.map(() => 3), 'bits of each layer', { ty: 'int32', c: nm }], B: [B, 'budget in megabits', { d: 0 }] }, `${3 * tot} of ${n(B, 0)} Mbit used`);
    while (st++ < 20) { let bi = -1; N.forEach((v, i) => { if (p[i] < 3 && used + v <= B + 1e-9 && (bi < 0 || gain[i][p[i]] > gain[bi][p[bi]])) bi = i; }); if (bi < 0) break; p = p.slice(); p[bi]++; used += N[bi]; log.push(`${nm[bi]} → ${bs[p[bi]]}`); }
    s('Spend the budget greedily', 'b ← b + 1  for the layer with the largest g that still fits into B', ['g', 'B', 'b'], { b: [p.map(k => bs[k])] }, log.length ? log.join(',  ') : 'no layer can be raised within this budget');
    s('Check the average', 'bpw = @{Σ_l b_l · N_l}{Σ_l N_l}', ['b', 'N'], { bpw: [used / tot, 'average bits per weight', { d: 3 }], 'e_{total}': [sum(p.map((k, i) => e[i][k])), 'sum of the layer errors', { d: 2 }] }, `@{${used}}{${tot}} = ${N3(used / tot)}, target ${c.t}`);
  },
  note: 'ExLlama’s own optimizer is more careful than this greedy one, but it balances the same two tables: size and measured error.'
});

add('smooth', {
  t: 'SmoothQuant: move the difficulty from activations to weights',
  task: 'The activations of a transformer have a few channels that are many times larger than the rest. Dividing each channel by a factor and multiplying the matching row of the weight by the same factor leaves the product unchanged and makes both sides easy for int8.',
  ctl: [{ k: 'α', label: 'Strength α', v: 0.5, o: [[0, '0 (all into the weights)'], [0.5, '0.5'], [0.8, '0.8'], [1, '1']].map(o => o[0] === 0 ? [0, '0 (weights made uniform)'] : o[0] === 1 ? [1, '1 (activations made uniform)'] : o) }, BITS(8, [8, 6, 4])],
  given: () => ({ X: [HS, 'Hidden states: 3 tokens × 4 channels. Channel 3 is the outlier.', { d: 1 }], W: [HW, 'Weight of the next linear layer: 4 inputs × 3 outputs.', { d: 2 }] }),
  run({ X, W }, c, s) {
    const a = T(X).map(amax), w = W.map(amax), S = a.map((v, j) => v ** c.α / w[j] ** (1 - c.α)), X2 = X.map(r => r.map((v, j) => v / S[j])), W2 = W.map((r, i) => r.map(v => v * S[i])), Y = mul(X, W), q = A => fq(A, amax(A) / qm(c.b), c.b), E0 = sub(mul(q(X), q(W)), Y), E1 = sub(mul(q(X2), q(W2)), Y), rt = a => Math.max(...a) / Math.min(...a);
    s('Measure both ranges, channel by channel', 'a_j = max_t |X_{tj}|,   w_j = max_k |W_{jk}|', ['X', 'W'], { a: [a, 'largest activation of each channel', { d: 2 }], w: [w, 'largest weight behind each channel', { d: 2 }] }, `activations differ by a factor of ${N1(rt(a))}`);
    s('Compute the smoothing factors', 's_j = @{a_j^α}{w_j^{1−α}}', ['a', 'w'], { s: [S, 'one factor per channel'] }, `α = ${c.α}`, (i, j) => `@{${N2(a[j])}^{${c.α}}}{${N2(w[j])}^{${n(1 - c.α, 1)}}} = ${N3(S[j])}`);
    s('Divide the activations, multiply the weights', 'X_s = X diag(s)^{−1},   W_s = diag(s) W', ['X', 'W', 's'], { 'X_s': [X2, 'smoothed activations'], 'W_s': [W2, 'smoothed weights'] }, `activation channels now differ by a factor of ${N1(rt(T(X2).map(amax)))}`, { 'X_s': (i, j) => `@{${N1(X[i][j])}}{${N3(S[j])}} = ${N3(X2[i][j])}`, 'W_s': (i, j) => `${N2(W[i][j])} · ${N3(S[i])} = ${N3(W2[i][j])}` });
    s('Check the product', 'Y = X_s W_s', ['X_s', 'W_s'], { Y: [mul(X2, W2), 'the same output as before'] }, `largest difference: ${n(amax(sub(mul(X2, W2), Y)), 12)}`);
    s('Quantize both sides, one scale each', 'E_{smooth} = Q(X_s) Q(W_s) − Y', ['X_s', 'W_s', 'Y'], { 'E_{plain}': [E0, 'output error if X and W are quantized directly', { d: 4 }], 'E_{smooth}': [E1, 'output error after smoothing', { d: 4 }] }, `${c.b} bits.  Mean squared error ${n(mse(E0, map(E0, () => 0)), 7)} without and ${n(mse(E1, map(E1, () => 0)), 7)} with smoothing`);
    s('Remove the division from the graph', 'γ_{norm} ← @{γ_{norm}}{s}', ['s'], { 'γ': [S.map(v => 1 / v), 'factors merged into the scale of the LayerNorm in front'] }, 'So nothing is added at run time.');
  }
});

add('zeroq', {
  t: 'ZeroQuant: many small scales, chosen on the fly',
  task: 'ZeroQuant gives every group of weight rows its own scale and every token its own activation scale. One token with a large value then no longer spoils the others.',
  ctl: [BITS(8, [8, 4])],
  given: () => ({ X: [HS.map((r, i) => i === 1 ? [0.5, -0.2, 0.7, 0.3] : r), 'Hidden states: 3 tokens × 4 channels. Two tokens hold a very large value.', { d: 1, r: ['token 1', 'token 2', 'token 3'] }], W: [T(HW), 'Weights: 3 outputs × 4 inputs.', { d: 2 }] }),
  run({ X, W }, c, s) {
    const m = qm(c.b), st = X.map(r => amax(r) / m), sT = amax(X) / m, Xt = X.map((r, i) => fq([r], st[i], c.b)[0]), Xg = fq(X, sT, c.b), sw = W.map(r => amax(r) / m), Wq = W.map((r, i) => fq([r], sw[i], c.b)[0]), Y = mul(X, T(W)), er = A => mul(A, T(Wq)).map((r, i) => mse(r, Y[i]));
    s('One weight scale for each row group', 's_W = @{max_j |W_{ij}|}{2^{b−1} − 1},   Ŵ = s_W · round(@{W}{s_W})', ['W'], { 's_W': [sw, 'weight scales, fixed at export', { d: 5 }], 'Ŵ': [Wq, 'quantized weights'] }, '');
    s('One activation scale for each token', 's_t = @{max_j |X_{tj}|}{2^{b−1} − 1}', ['X'], { 's_t': [st, 'measured while the model runs', { d: 5, c: ['token 1', 'token 2', 'token 3'] }] }, `one scale for the whole tensor would be ${N5(sT)}`, (i, j) => `@{${N1(amax(X[j]))}}{${m}} = ${N5(st[j])}`);
    s('Quantize', 'q_{tj} = round(@{X_{tj}}{s_t})', ['X', 's_t'], { q: [X.map((r, i) => sq([r], st[i], c.b)[0]), 'integer activations', I(c.b)] }, '', (i, j) => `round(@{${N1(X[i][j])}}{${N5(st[i])}}) = ${n(rne(X[i][j] / st[i]), 0)}`);
    s('Multiply', 'Ŷ = s_t · q Ŵ^T', ['q', 's_t', 'Ŵ'], { 'Ŷ': [mul(Xt, T(Wq)), 'layer output'] }, 'A scale per token can be pulled out of the sum, because a row of the product touches one token only. A scale per channel of X could not.');
    s('Compare the error of every token', 'mean_i (Ŷ_{ti} − Y_{ti})^2', ['Ŷ', 'X', 'W'], { 'e_{token}': [er(Xt), 'with one scale per token', { d: 8, c: ['token 1', 'token 2', 'token 3'] }], 'e_{tensor}': [er(Xg), 'with one scale for the tensor', { d: 8, c: ['token 1', 'token 2', 'token 3'] }] }, 'The quiet token gains most.');
  }
});

add('rptq', {
  t: 'RPTQ: sort the channels, then share scales',
  task: 'Channels of similar range are placed next to each other, so that a handful of scales is enough. The order is undone by permuting the weights of the next layer once, before export.',
  ctl: [{ k: 'g', label: 'Clusters', v: 3, o: [[1, '1'], [2, '2'], [3, '3']] }, BITS(4, [8, 4])],
  given: () => ({ X: [[[0.3, 6.1, -0.2, 1.4, 5.2, -1.1], [-0.4, -5.7, 0.1, 1.9, 6.4, 0.8], [0.2, 4.9, 0.3, -1.6, -5.9, 1.3]], 'Activations: 3 tokens × 6 channels.', { d: 1 }], w: [[0.2, -0.1, 0.4, 0.3, 0.15, -0.25], 'One row of the next weight.', { d: 2 }] }),
  run({ X, w }, c, s) {
    const lo = T(X).map(r => Math.min(...r)), hi = T(X).map(r => Math.max(...r)), r = lo.map((v, i) => Math.max(-v, hi[i])), P = range(6).sort((a, b) => r[a] - r[b]), sr = P.map(i => r[i]);
    let cuts = range(5).map(i => [sr[i + 1] - sr[i], i + 1]).sort((a, b) => b[0] - a[0]).slice(0, c.g - 1).map(v => v[1]).sort((a, b) => a - b); const cl = P.map((_, k) => cuts.filter(t => k >= t).length), m = qm(c.b), Sg = range(c.g).map(g => Math.max(...sr.filter((_, k) => cl[k] === g)) / m), Xp = X.map(row => P.map(i => row[i])), wp = P.map(i => w[i]), Xq = Xp.map(row => row.map((v, k) => Sg[cl[k]] * clip(rne(v / Sg[cl[k]]), -m, m)));
    s('Range of every channel', 'r_j = max_t |X_{tj}|', ['X'], { r: [r, 'one number for each channel', { d: 1 }] }, '');
    s('Sort the channels', 'π = argsort(r)', ['r'], { π: [P.map(i => i + 1), 'new order of the channels', 'int32'] }, `sorted ranges: ${sr.map(N1).join(', ')}`);
    s('Cut into clusters', 'k = cluster(r[π])', ['r', 'π'], { k: [cl.map(v => v + 1), 'cut at the widest gaps between neighbours. RPTQ uses k-means on minimum and maximum', 'int32'] }, `${c.g} cluster${c.g > 1 ? 's' : ''}`);
    s('Permute activations and weights together', 'X_π = X[:, π],   w_π = w[π]', ['X', 'w', 'π'], { 'X_π': [Xp, 'reordered activations', { d: 1 }], 'w_π': [wp, 'reordered weights', { d: 2 }] }, 'A sum does not care about the order of its terms, so X_π w_π = X w.');
    s('One scale for each cluster', 's_k = @{max r in cluster k}{2^{b−1} − 1}', ['r', 'k', 'π'], { s: [Sg, 'activation scales', { d: 4 }] }, '');
    s('Quantize and compare', 'X̂ = s[k] · round(@{X_π}{s[k]}),   e = X̂ w_π − X w', ['X_π', 's', 'k', 'w_π', 'X', 'w'], { 'X̂': [Xq, 'quantized activations', { d: 2 }], e: [Xq.map((row, i) => dot(row, wp) - dot(X[i], w)), 'output error of each token', { d: 4 }] }, `one scale for all channels: ${list(X.map(row => dot(fq(row, amax(X) / m, c.b), w) - dot(row, w)), 4)}`);
  }
});

add('omni', {
  t: 'OmniQuant: learn the smoothing and the clip',
  task: 'SmoothQuant uses a formula for its factors, and min–max a formula for the clip. OmniQuant makes both trainable and optimises them block by block so that the output of the quantized block matches the float one.',
  ctl: [BITS(4, [6, 4]), { k: 'it', label: 'Search steps', v: 40, o: [[5, '5'], [40, '40'], [200, '200']] }],
  given: () => ({ X: [HS, 'Hidden states with an outlier channel.', { d: 1 }], W: [HW, 'Weight: 4 inputs × 3 outputs.', { d: 2 }] }),
  run({ X, W }, c, s) {
    const m = qm(c.b), Y = mul(X, W), a = T(X).map(amax), w = W.map(amax), s0 = a.map((v, j) => Math.sqrt(v / w[j])), f = (S, g) => { const A = X.map(r => r.map((v, j) => v / S[j])), B = W.map((r, i) => r.map(v => v * S[i])); return mse(mul(fq(A, g[0] * amax(A) / m, c.b), fq(B, g[1] * amax(B) / m, c.b)), Y); };
    let S = s0.slice(), g = [1, 1], L = f(S, g); const L0 = L; for (let t = 0; t < c.it; t++) { const h = 0.2 * (1 - t / c.it) + 0.01, k = t % 6; for (const d of [1 + h, 1 / (1 + h)]) { const S2 = S.slice(), g2 = g.slice(); if (k < 4) S2[k] *= d; else g2[k - 4] = Math.min(1, g2[k - 4] * d); const l = f(S2, g2); if (l < L) { L = l; S = S2; g = g2; break; } } }
    s('Record the float output', 'Y = X W', ['X', 'W'], { Y: [Y, 'target'] }, '');
    s('Start the factors at SmoothQuant’s values', 's_j = √(@{max|X_{:j}|}{max|W_{j:}|})', ['X', 'W'], { s: [s0, 'trainable equalization factors'] }, '');
    s('Start the clips at the full range', 'γ_X = 1,   γ_W = 1', [], { γ: [[1, 1], 'trainable fractions of the range that is kept, for activations and weights', { c: ['X', 'W'] }] }, '');
    s('Write the block loss', 'L = mean((Q_{γ_X}(X/s) · Q_{γ_W}(sW) − Y)^2)', ['X', 'W', 's', 'γ', 'Y'], { L: [L0, 'reconstruction error of the block', { d: 6 }] }, `at the start: ${n(L0, 6)}`);
    s('Improve all parameters together', 's ← s − η · @{∂L}{∂s},   γ ← γ − η · @{∂L}{∂γ}', ['s', 'γ', 'L'], { s: [S], γ: [g], L: [L] }, `after ${c.it} steps the loss is ${n(L, 6)}. OmniQuant uses gradients through the straight-through estimator; this page tries small changes one at a time, which needs no gradient.`);
    s('Merge what was learned', 'W ← Q(sW),   norm ← norm / s', ['W', 's', 'γ'], { W: [W.map((r, i) => r.map(v => v * S[i]))] }, 'As with SmoothQuant, no operation is added.');
  }
});

add('quarot', {
  t: 'QuaRot: rotate the hidden states so that no channel stands out',
  task: 'An orthogonal matrix spreads one large value over all channels. If the states are rotated by R and the weight by R^T, the product is unchanged, and both tensors are easier to quantize to 4 bits.',
  ctl: [BITS(4, [8, 4]), { k: 'r', label: 'Rotation', v: 'h', o: [['h', 'Hadamard'], ['i', 'None (identity)']] }],
  given: () => ({ X: [HS, 'Hidden states: 3 tokens × 4 channels with one massive channel.', { d: 1 }], W: [HW, 'Weight: 4 inputs × 3 outputs.', { d: 2 }] }),
  run({ X, W }, c, s) {
    const Rr = c.r === 'h' ? HD : eye(4), Xr = mul(X, Rr), Wr = mul(T(Rr), W), Y = mul(X, W), q = A => A.map(r => fq([r], amax(r) / qm(c.b), c.b)[0]), Sw = T(Wr).map(r => amax(r) / qm(c.b)), Wq = T(T(Wr).map((r, i) => fq([r], Sw[i], c.b)[0])), pk = A => mean(A.map(r => amax(r) / Math.sqrt(mean(r.map(v => v * v)))));
    s('Take an orthogonal matrix', 'R = @{1}{√n} · Hadamard_n,   R R^T = I', [], { R: [Rr, 'rotation; its entries are ±½ for n = 4', { d: 1 }] }, 'Multiplying by a Hadamard matrix needs only additions, n·log n of them.');
    s('Rotate the hidden states', 'X_r = X R', ['X', 'R'], { 'X_r': [Xr, 'rotated states'] }, `peak divided by root mean square of a token: ${N2(pk(X))} before, ${N2(pk(Xr))} after`, (i, j) => `${X[i].map((v, k) => sg(v * Rr[k][j], 2)).join(' ')} = ${N3(Xr[i][j])}`);
    s('Rotate the weight the other way', 'W_r = R^T W', ['W', 'R'], { 'W_r': [Wr, 'rotated weights, computed once and stored'] }, '');
    s('Check the product', 'Y = X_r W_r', ['X_r', 'W_r'], { Y: [mul(Xr, Wr), 'unchanged output'] }, `X R R^T W = X W.  Largest difference: ${n(amax(sub(mul(Xr, Wr), Y)), 12)}`);
    s('Quantize both', 'X̂_r = quant(X_r) with a scale for each token,   Ŵ_r = quant(W_r) with a scale for each output', ['X_r', 'W_r'], { 'X̂_r': [q(Xr), 'quantized states'], 'Ŵ_r': [Wq, 'quantized weights'] }, `${c.b} bits`);
    const E = sub(mul(q(Xr), Wq), Y), E0 = sub(mul(q(X), T(T(W).map(r => fq([r], amax(r) / qm(c.b), c.b)[0]))), Y);
    s('Compare with quantizing directly', 'E = X̂_r Ŵ_r − X W', ['X̂_r', 'Ŵ_r', 'Y'], { E: [E, 'output error with this rotation', { d: 4 }], 'E_0': [E0, 'output error without rotation', { d: 4 }] }, `mean squared error ${N5(mean(map(E, x => x * x)))} against ${N5(mean(map(E0, x => x * x)))}`);
  },
  note: 'Between blocks, R of one layer cancels R^T of the next, so most rotations vanish into the weights. A few remain, for example inside attention.'
});

add('spin', {
  t: 'SpinQuant: learn the rotation',
  task: 'Random rotations help on average, and some help much more than others. SpinQuant trains the rotation on the loss of the quantized model, moving along the surface of orthogonal matrices so that it always stays a rotation. In two dimensions a rotation is a single angle.',
  ctl: [BITS(4, [4, 3]), { k: 'a', label: 'Starting angle', v: 20, o: [[0, '0°'], [20, '20°'], [45, '45°']] }],
  given: () => ({ X: [[[6.2, 0.7], [-5.1, 0.9], [7.4, -0.4], [4.8, 1.1]], 'Four tokens × 2 channels.', { d: 1 }], W: [[[0.12, -0.3], [0.45, 0.28]], 'Weight: 2 × 2.', { d: 2 }] }),
  run({ X, W }, c, s) {
    const rot = t => [[Math.cos(t), -Math.sin(t)], [Math.sin(t), Math.cos(t)]], Y = mul(X, W), q = A => A.map(r => fq([r], amax(r) / qm(c.b), c.b)[0]), L = t => mse(mul(q(mul(X, rot(t))), mul(T(rot(t)), W)), Y), t0 = c.a * Math.PI / 180, h = 0.05, G = (L(t0 + h) - L(t0 - h)) / (2 * h); let t = t0, b = { t, L: L(t) }; const as = range(10).map(k => k * 10), Ls = as.map(a => L(a * Math.PI / 180));
    s('Start with a rotation', 'R = [cos θ, −sin θ;  sin θ, cos θ]', [], { R: [rot(t0), 'orthogonal matrix'] }, `θ = ${c.a}°`);
    s('Rotate, quantize, compare', 'X_r = X R,   L = mean((Q(X_r) R^T W − X W)^2)', ['X', 'W', 'R'], { 'X_r': [mul(X, rot(t0)), 'rotated states'], L: [L(t0), 'loss', { d: 6 }] }, `L = ${n(L(t0), 6)}`);
    s('Take the gradient along the rotations', 'g = @{∂L}{∂θ}', ['L'], { g: [G, 'slope with respect to the angle, measured by a small change of θ', { d: 5 }] }, 'In n dimensions the gradient is projected onto skew-symmetric matrices, which are the directions in which a rotation can turn.');
    s('Look at the whole landscape', 'L(θ) = the same loss for θ = 0° … 90°', ['X', 'W'], { 'L(θ)': [Ls, 'loss at ten angles; the framed one is lowest', { d: 5, c: as.map(a => a + '°'), hl: (i, j) => j === Ls.indexOf(Math.min(...Ls)) }] }, 'Rounding makes the curve rough. In high dimensions only gradient descent is possible.');
    for (let k = 0; k < 60; k++) { const g = (L(t + h) - L(t - h)) / (2 * h); t -= 0.04 * (1 - k / 60) * Math.sign(g); const l = L(t); if (l < b.L) b = { t, L: l }; }
    s('Update with a Cayley step', 'R ← (I − @{η}{2}A)^{−1} (I + @{η}{2}A) R', ['R', 'g'], { R: [rot(b.t)], L: [b.L] }, `after 60 small turns: θ = ${N1(b.t * 180 / Math.PI)}°,  L = ${n(b.L, 6)}`);
    s('Check that it is still a rotation', 'I = R R^T', ['R'], { I: [mul(rot(b.t), T(rot(b.t))), 'the identity, as it must be'] }, 'A plain gradient step would have left the surface.');
  }
});

add('flat', {
  t: 'DuQuant, FlatQuant, OSTQuant: transforms with more freedom',
  task: 'A rotation cannot make a small channel large. Adding a scale for each channel, a permutation, or a general invertible matrix gives more freedom, at the price of an inverse on the weight side.',
  ctl: [{ k: 'm', label: 'Transform', v: 'ost', o: [['du', 'DuQuant: permute, then rotate blocks'], ['ost', 'OSTQuant: scale and rotate'], ['fl', 'FlatQuant: invertible matrix']] }, BITS(4, [6, 4])],
  given: () => ({ X: [HS.map(r => [r[0], r[2], r[1], r[3] * 0.3]), 'Hidden states: 3 tokens × 4 channels.', { d: 2 }], W: [HW, 'Weight: 4 inputs × 3 outputs.', { d: 2 }] }),
  run({ X, W }, c, s) {
    const a = T(X).map(amax), h2 = [[1, 1], [1, -1]].map(r => r.map(v => v / Math.SQRT2)), blk = eye(4).map((r, i) => r.map((_, j) => (i >> 1) === (j >> 1) ? h2[i & 1][j & 1] : 0)); let P1, P2, d1, d2;
    if (c.m === 'du') { const o = range(4).sort((x, y) => a[y] - a[x]), z = [o[0], o[3], o[1], o[2]]; P1 = range(4).map(i => range(4).map(j => z[j] === i ? 1 : 0)); P2 = blk; d1 = 'permutation that puts the largest channel next to the smallest'; d2 = 'rotation of each pair of channels'; }
    else if (c.m === 'ost') { P1 = range(4).map(i => range(4).map(j => i === j ? 1 / Math.sqrt(a[i]) : 0)); P2 = HD; d1 = 'diagonal scales'; d2 = 'rotation'; }
    else { P1 = range(4).map(i => range(4).map(j => i === j ? 1 / a[i] ** 0.7 : 0.05 / a[i] ** 0.7)); P2 = HD; d1 = 'a trained matrix would stand here; this one is a scaled identity with small extra entries'; d2 = 'its second factor. FlatQuant uses a Kronecker product of two small matrices to keep this cheap'; }
    const A = mul(P1, P2), Ai = inv(A), Xt = mul(X, A), Wt = mul(Ai, W), Y = mul(X, W), q = V => V.map(r => fq([r], amax(r) / qm(c.b), c.b)[0]), qw = V => T(q(T(V))), E = sub(mul(q(Xt), qw(Wt)), Y), E0 = sub(mul(q(X), qw(W)), Y), pk = V => mean(V.map(r => amax(r) / Math.sqrt(mean(r.map(v => v * v)))));
    s('Range of every channel', 'a_j = max_t |X_{tj}|', ['X'], { a: [a, 'largest value of each channel', { d: 2 }] }, '');
    s('Build the transform from two factors', 'A = P_1 P_2', ['a'], { 'P_1': [P1, d1], 'P_2': [P2, d2], A: [A, 'the full transform'] }, '');
    s('Invert it for the weights', 'A^{−1} = inverse(A)', ['A'], { 'A^{−1}': [Ai, 'for a rotation or permutation this is the transpose; here it may need a real inverse'] }, '');
    s('Transform both sides', 'X_t = X A,   W_t = A^{−1} W', ['X', 'W', 'A', 'A^{−1}'], { 'X_t': [Xt, 'transformed states'], 'W_t': [Wt, 'transformed weights'] }, `peak divided by root mean square of a token: ${N2(pk(X))} before, ${N2(pk(Xt))} after.  X_t W_t equals X W within ${n(amax(sub(mul(Xt, Wt), Y)), 12)}`);
    s('Quantize and compare', 'E = Q(X_t) Q(W_t) − X W', ['X_t', 'W_t', 'X', 'W'], { E: [E, 'output error with the transform', { d: 4 }], 'E_0': [E0, 'output error without', { d: 4 }] }, `mean squared error ${N5(sqn(E) / 9)} against ${N5(sqn(E0) / 9)}. In the papers the free parameters are trained on calibration data.`);
  }
});

add('kvq', {
  t: 'KV-cache quantization: keys by channel, values by token',
  task: 'The cache of keys and values grows with every token. KIVI found that keys have outlier channels, which stay the same for all tokens, while values do not. So keys share a scale down each channel, and values across each token.',
  ctl: [BITS(2, [8, 4, 2])],
  given: () => ({ K: [[[5.1, 0.3, -0.4, 0.2], [4.7, -0.2, 0.5, 0.1], [5.4, 0.4, -0.1, -0.3]], 'Keys of 3 tokens × 4 channels. Channel 1 is always large.', { d: 1 }], V: [[[0.4, -0.6, 0.2, 0.5], [1.8, -2.2, 0.9, 1.4], [0.1, 0.3, -0.2, -0.1]], 'Values of the same tokens.', { d: 1 }], q: [[0.2, 0.9, -0.5, 0.3], 'Query of the new token.', { d: 1 }] }),
  run({ K, V, q }, c, s) {
    const L = 2 ** c.b - 1, Qv = r => { const lo = Math.min(...r), S = (Math.max(...r) - lo) / L || 1; return { lo, S, q: r.map(v => rne((v - lo) / S)), d: r.map(v => lo + S * rne((v - lo) / S)) }; }, kc = T(K).map(Qv), kt = K.map(Qv), vt = V.map(Qv), Kd = T(kc.map(o => o.d)), Kb = kt.map(o => o.d), Vd = vt.map(o => o.d), at = (K, V) => { const a = WALK.h.softmax(K.map(k => dot(k, q) / 2)); return { a, o: T(V).map(v => dot(v, a)) }; }, A = at(K, V), B = at(Kd, Vd), C = at(Kb, Vd);
    s('Quantize keys down each channel', 's_K = @{max_t K_{tj} − min_t K_{tj}}{2^b − 1},   q_K = round(@{K − min_t K}{s_K})', ['K'], { 's_K': [kc.map(o => o.S), 'one scale for each channel'], 'q_K': [T(kc.map(o => o.q)), 'stored keys', U(c.b)] }, `${c.b} bits, with a minimum for each channel`, { 'q_K': (i, j) => `round(@{${N1(K[i][j])} − (${N1(kc[j].lo)})}{${N3(kc[j].S)}}) = ${kc[j].q[i]}` });
    s('Quantize values along each token', 's_V = @{max_j V_{tj} − min_j V_{tj}}{2^b − 1},   q_V = round(@{V − min_j V}{s_V})', ['V'], { 's_V': [vt.map(o => o.S), 'one scale for each token'], 'q_V': [vt.map(o => o.q), 'stored values', U(c.b)] }, 'A new token gets its own scales, so nothing already stored has to change. For keys KIVI waits until a group of tokens is full.', { 'q_V': (i, j) => `round(@{${N1(V[i][j])} − (${N1(vt[i].lo)})}{${N3(vt[i].S)}}) = ${vt[i].q[j]}` });
    s('Decode when the cache is read', 'K̂ = l_K + s_K · q_K,   V̂ = l_V + s_V · q_V,   with l the minimum', ['q_K', 's_K', 'q_V', 's_V'], { 'K̂': [Kd, 'keys used by attention', { d: 2 }], 'V̂': [Vd, 'values used by attention', { d: 2 }] }, `error of the keys: ${N5(mse(Kd, K))} by channel, ${N5(mse(Kb, K))} if they were done by token`);
    s('Attend', 'a = softmax(@{K̂ q}{√d}),   o = Σ_t a_t V̂_t', ['K̂', 'V̂', 'q'], { a: [B.a, 'attention of the new token over the cache'], o: [B.o, 'attention output'] }, `exact attention: ${list(A.a)}`);
    s('Compare', 'e = o − o_{exact}', ['o', 'K', 'V', 'q'], { e: [B.o.map((v, i) => v - A.o[i]), 'error of the output'], 'e_{K by token}': [C.o.map((v, i) => v - A.o[i]), 'error if keys were quantized by token as well'] }, `16-bit cache: ${16} bits per number; here ${c.b} plus scales`);
  }
});
})();
