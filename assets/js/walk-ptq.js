/* walk-ptq.js: classic post-training quantization and bit allocation. Loaded by walk.js; the same file in every guide that uses it. */
(function () {
'use strict';
const WALK = typeof module !== 'undefined' && module.exports ? require('./walk.js') : window.WALK;
const { map, zip, flat, sum, mean, min, max, amax, mse, T, dot, mul, range, clip, rne, n, sg, list, norm, inv, sq, fq, erf, hess, softmax } = WALK.h, R = WALK.R18, add = WALK.add;
const I = b => 'int' + b, U = b => 'uint' + b, N2 = x => n(x, 2), N3 = x => n(x, 3), N4 = x => n(x, 4), N5 = x => n(x, 5);
const BITS = (v, l) => ({ k: 'b', label: 'Bits', v, o: l.map(x => [x, x + ' bits']) }), IT = (v, l) => ({ k: 'it', label: 'Iterations', v, o: l.map(x => [x, String(x)]) });
const sub = (A, B) => zip(A, B, (x, y) => x - y), qm = b => 2 ** (b - 1) - 1;
const VX = R.X.slice(0, 6), VW = [R.A[1], R.A[2]], w1 = R.A[1];

add('cle', {
  t: 'Cross-layer equalization: move range from one layer to the next',
  task: 'Two layers with a ReLU between them. Dividing an output channel of the first by s and multiplying the matching input channel of the second by s changes nothing, because ReLU(s·x) = s·ReLU(x) for s > 0. The factors are chosen so that both layers get the same range.',
  ctl: [BITS(8, [8, 6, 4])],
  given: () => ({ 'W_1': [[[0.04, -0.03, 0.05], [1.8, -2.2, 0.9], [0.3, 0.5, -0.4]], 'First layer: 3 output channels (rows) × 3 inputs.', { d: 3 }], 'W_2': [[[2.6, 0.03, -0.5], [-1.9, 0.05, 0.7]], 'Second layer: 2 outputs × 3 input channels (columns).', { d: 3 }], x: [[1, -0.6, 0.4], 'One input vector.', { d: 1 }] }),
  run({ 'W_1': A, 'W_2': B, x }, c, s) {
    const r1 = A.map(amax), r2 = T(B).map(amax), S = r1.map((r, i) => Math.sqrt(r * r2[i]) / r2[i]), A2 = A.map((r, i) => r.map(v => v / S[i])), B2 = B.map(r => r.map((v, i) => v * S[i]));
    s('Measure the range of every shared channel', 'r_i = max_j |W_{1,ij}|,   p_i = max_j |W_{2,ji}|', ['W_1', 'W_2'], { r: [r1, 'range of each output channel of layer 1'], p: [r2, 'range of each input channel of layer 2'] }, `channels of layer 1 differ by a factor of ${n(Math.max(...r1) / Math.min(...r1), 0)}`);
    s('Choose the factors', 's_i = @{√(r_i · p_i)}{p_i}', ['r', 'p'], { s: [S, 'one factor per channel'] }, '', (i, j) => `s_{${j + 1}} = @{√(${N3(r1[j])} · ${N3(r2[j])})}{${N3(r2[j])}} = ${N3(S[j])}`);
    s('Rescale both layers', 'W_{1,i:} ← @{W_{1,i:}}{s_i},   W_{2,:i} ← W_{2,:i} · s_i', ['W_1', 'W_2', 's'], { 'W_1': [A2], 'W_2': [B2] }, 'The bias of layer 1 would be divided by s_i as well.', { 'W_1': (i, j) => `@{${N3(A[i][j])}}{${N3(S[i])}} = ${N3(A2[i][j])}`, 'W_2': (i, j) => `${N3(B[i][j])} · ${N3(S[j])} = ${N3(B2[i][j])}` });
    s('Check the ranges', 'r = max_j |W_{1,ij}|,   p = max_j |W_{2,ji}|', ['W_1', 'W_2'], { r: [A2.map(amax)], p: [T(B2).map(amax)] }, 'Each channel now has the same range on both sides.');
    const f = (P, Q) => { const h = P.map(p => Math.max(0, dot(p, x))); return Q.map(r => dot(r, h)); }, qt = W => fq(W, amax(W) / qm(c.b), c.b), y = f(A, B), y2 = f(A2, B2), e0 = f(qt(A), qt(B)).map((v, i) => v - y[i]), e1 = f(qt(A2), qt(B2)).map((v, i) => v - y[i]);
    s('Check that the network is the same', 'y = W_2 · ReLU(W_1 x)', ['W_1', 'W_2', 'x'], { y: [y, 'output before equalization', { d: 4 }], "y'": [y2, 'output after equalization', { d: 4 }] }, 'The two vectors agree.');
    s('Quantize per tensor, with and without', 'e_{after} = Q(W_2) · ReLU(Q(W_1) x) − y', ['W_1', 'W_2', 'x', 'y'], { 'e_{before}': [e0, 'output error if the original layers are quantized', { d: 4 }], 'e_{after}': [e1, 'output error after equalization', { d: 4 }] }, `${c.b}-bit weights, one scale per layer.  Length of the error: ${N4(norm(e0))} before, ${N4(norm(e1))} after`);
  }
});

add('bc', {
  t: 'Bias correction: remove the average shift that rounding leaves',
  task: 'Rounding a small kernel can push most of its weights the same way. The outputs of that channel then move by a nearly constant amount, and a constant can be subtracted in the bias.',
  ctl: [BITS(4, [4, 3, 2])],
  given: () => ({ W: [R.A, 'Four real output channels of ResNet-18, four weights each.', {}], X: [R.X.slice(0, 5), 'Five calibration inputs, taken from the same network.', {}], b: [[0, 0, 0, 0], 'Bias of the four output channels.', {}] }),
  run({ W, X, b }, c, s) {
    const S = amax(W) / qm(c.b), D = fq(W, S, c.b), eps = sub(D, W), Ex = T(X).map(mean), d = eps.map(r => dot(r, Ex));
    s('Quantize the weights', 's = @{max|W|}{2^{b−1} − 1},   Ŵ = s · round(@{W}{s})', ['W'], { s: [S, 'one scale for the tensor', { d: 5 }], 'Ŵ': [D, 'quantized weights'] }, `s = ${N5(S)}`, (i, j) => `${N5(S)} · round(${N3(W[i][j] / S)}) = ${N3(D[i][j])}`);
    s('Take the weight error', 'ε = Ŵ − W', ['Ŵ', 'W'], { ε: [eps, 'error of each weight'] }, '', (i, j) => `${N3(D[i][j])} − (${N3(W[i][j])}) = ${N3(eps[i][j])}`);
    s('Average the calibration inputs', 'x̄ = mean over the samples', ['X'], { 'x̄': [Ex, 'mean input of each channel'] }, 'After a ReLU the mean is never zero, which is why the shift appears.', (i, j) => `mean(${T(X)[j].map(N3).join(', ')}) = ${N3(Ex[j])}`);
    s('Predict the shift of every output', 'Δ = ε · x̄', ['ε', 'x̄'], { Δ: [d, 'expected output error of each channel'] }, '', (i, j) => `${eps[j].map((e, k) => `(${N3(e)})(${N3(Ex[k])})`).join(' + ')} = ${N3(d[j])}`);
    s('Subtract it from the bias', 'b ← b − Δ', ['b', 'Δ'], { b: [b.map((v, i) => v - d[i])] }, 'No extra operation at run time: the bias is added anyway.');
    const E1 = sub(mul(X, T(D)), mul(X, T(W))), E2 = map(E1, (e, i, j) => e - d[j]), q = E => mean(map(E, x => x * x));
    s('Compare the output errors', 'E_{before} = X Ŵ^T − X W^T,   E_{after} = E_{before} + b', ['X', 'W', 'Ŵ', 'b'], { 'E_{before}': [E1, 'error for each sample (row) and channel (column), old bias', { d: 2 }], 'E_{after}': [E2, 'error with the corrected bias', { d: 2 }] }, `mean squared error: ${N4(q(E1))} before, ${N4(q(E2))} after`);
  }
});

add('bnre', {
  t: 'BatchNorm re-estimation: measure the statistics again',
  task: 'BatchNorm keeps the mean and variance it saw in training. After quantization or pruning, the features it receives have moved. A few forward passes with the compressed layer give new statistics; no weight is trained.',
  given: () => ({ Y: [[[1.9, 0.4], [2.6, -0.3], [1.2, 0.9], [3.1, 0.2]], 'Outputs of the original layer: 4 samples × 2 channels.', { d: 2 }], 'Ŷ': [[[1.5, 1.0], [2.0, 0.5], [0.9, 1.4], [2.4, 0.8]], 'Outputs of the same layer after quantization.', { d: 2 }], μ: [[2.2, 0.3], 'Stored mean of each channel.', { d: 3 }], v: [[0.515, 0.185], 'Stored variance of each channel.', {}] }),
  run({ Y, 'Ŷ': Q, μ: mu, v }, c, s) {
    const nrm = (A, m, vv) => map(A, (x, i, j) => (x - m[j]) / Math.sqrt(vv[j] + 1e-5)), Z = nrm(Y, mu, v), Z1 = nrm(Q, mu, v), m2 = T(Q).map(mean), v2 = T(Q).map((r, i) => mean(r.map(x => (x - m2[i]) ** 2))), Z2 = nrm(Q, m2, v2);
    s('Normalise the original features', 'Z = @{Y − μ}{√(v + ε)}', ['Y', 'μ', 'v'], { Z: [Z, 'what the next layer was trained on', { d: 2 }] }, `channel means: ${list(T(Z).map(mean), 2)}`, (i, j) => `@{${N2(Y[i][j])} − ${N2(mu[j])}}{√${N3(v[j])}} = ${N2(Z[i][j])}`);
    s('Normalise the quantized features with the old statistics', 'Z_{old} = @{Ŷ − μ}{√(v + ε)}', ['Ŷ', 'μ', 'v'], { 'Z_{old}': [Z1, 'features the next layer receives today', { d: 2 }] }, `channel means: ${list(T(Z1).map(mean), 2)}. They are no longer zero.`, (i, j) => `@{${N2(Q[i][j])} − ${N2(mu[j])}}{√${N3(v[j])}} = ${N2(Z1[i][j])}`);
    s('Measure the new statistics', 'μ ← mean(Ŷ),   v ← mean((Ŷ − μ)^2)', ['Ŷ'], { μ: [m2], v: [v2] }, `from ${Q.length} samples here; a few hundred images in practice`, { μ: (i, j) => `mean(${T(Q)[j].map(N2).join(', ')}) = ${N3(m2[j])}`, v: (i, j) => `mean of (Ŷ − ${N3(m2[j])})^2 = ${N3(v2[j])}` });
    s('Normalise again', 'Z_{new} = @{Ŷ − μ}{√(v + ε)}', ['Ŷ', 'μ', 'v'], { 'Z_{new}': [Z2, 'centred features with unit variance', { d: 2 }] }, `distance to the original features: ${N3(Math.sqrt(mse(Z1, Z)))} with the old statistics, ${N3(Math.sqrt(mse(Z2, Z)))} with the new ones`, (i, j) => `@{${N2(Q[i][j])} − ${N3(m2[j])}}{√${N3(v2[j])}} = ${N2(Z2[i][j])}`);
  }
});

add('dfq', {
  t: 'Data-free ranges: read them from BatchNorm',
  task: 'No image is available. The BatchNorm layer before the activation says what the features look like: after it, channel i is roughly normal with mean β and standard deviation γ. That is enough to set the range and to correct the bias.',
  ctl: [{ k: 'n', label: 'Range in standard deviations', v: 6, o: [[3, '3'], [6, '6 (as in DFQ)']] }],
  given: () => ({ β: [[0.6, -0.4, 1.5], 'Shift of each BatchNorm channel: the mean of its output.', { d: 2 }], γ: [[0.5, 0.8, 0.3], 'Scale of each BatchNorm channel: its standard deviation.', { d: 2 }], ε: [[[0.02, -0.01, 0.015], [-0.03, 0.02, 0.01]], 'Rounding error Ŵ − W of the next layer: 2 outputs × 3 inputs.', {}] }),
  run({ β: b, γ: g, ε: e }, c, s) {
    const Phi = x => 0.5 * (1 + erf(x / Math.SQRT2)), phi = x => Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI), hi = b.map((v, i) => Math.max(0, v + c.n * g[i])), r = Math.max(...hi), Ex = b.map((v, i) => g[i] * phi(v / g[i]) + v * Phi(v / g[i])), d = e.map(row => dot(row, Ex));
    s('Take the range from the statistics', 'r_i = max(0, β_i + n · γ_i)', ['β', 'γ'], { r: [hi, 'largest value to expect after the ReLU, per channel', { d: 2 }] }, `n = ${c.n}`, (i, j) => `${N2(b[j])} + ${c.n} · ${N2(g[j])} = ${N2(hi[j])}`);
    s('Set the activation scale', 's = @{max_i r_i}{255}', ['r'], { s: [r / 255, 'uint8 scale for the whole activation', { d: 5 }] }, `s = @{${N2(r)}}{255} = ${N5(r / 255)}`);
    s('Compute the mean after the ReLU', 'x̄_i = γ_i · φ(@{β_i}{γ_i}) + β_i · Φ(@{β_i}{γ_i})', ['β', 'γ'], { 'x̄': [Ex, 'mean of a normal variable whose negative half is set to 0. φ is the normal density, Φ its cumulative distribution'] }, '', (i, j) => `${N2(g[j])} · ${N3(phi(b[j] / g[j]))} ${sg(b[j], 2)} · ${N3(Phi(b[j] / g[j]))} = ${N3(Ex[j])}`);
    s('Correct the bias of the next layer without data', 'Δ = ε · x̄,   b ← b − Δ', ['ε', 'x̄'], { Δ: [d, 'amount to subtract from each bias', { d: 5 }] }, 'The same correction as with calibration images, with a computed mean in place of a measured one.', (i, j) => `${e[j].map((v, k) => `(${N3(v)})(${N3(Ex[k])})`).join(' + ')} = ${N5(d[j])}`);
  }
});

add('zsq', {
  t: 'Zero-shot data: make an input that BatchNorm believes in',
  task: 'ZeroQ starts from noise and changes the input, not the weights, until the statistics inside the network match the stored BatchNorm values. The result can be used for calibration. GDFQ and GENIE train a generator that produces many such inputs.',
  ctl: [IT(50, [1, 10, 50])],
  given: () => ({ X: [[[0.5, -1.2], [-0.3, 0.8], [1.1, 0.1], [-0.9, 0.4]], 'Four random inputs with two features each.', { d: 2 }], W: [[[0.8, -0.5], [0.3, 0.9]], 'First layer of the trained network: 2 inputs × 2 channels.', { d: 1 }], m: [[1.0, -0.5], 'Stored BatchNorm mean of the two channels.', { d: 2 }], d: [[0.9, 1.1], 'Stored BatchNorm standard deviation.', { d: 2 }] }),
  run({ X, W, m: m0, d: s0 }, c, s) {
    const st = X => { const Y = mul(X, W), m = T(Y).map(mean), sd = T(Y).map((r, i) => Math.sqrt(mean(r.map(v => (v - m[i]) ** 2)))); return { Y, m, sd, L: sum(m.map((v, i) => (v - m0[i]) ** 2)) + sum(sd.map((v, i) => (v - s0[i]) ** 2)) }; };
    const gr = X => { const a = st(X), N = X.length; return mul(map(a.Y, (y, i, j) => 2 * (a.m[j] - m0[j]) / N + 2 * (a.sd[j] - s0[j]) * (y - a.m[j]) / (N * a.sd[j])), T(W)); }, a = st(X), G = gr(X), lr = 0.5, go = (X, G) => zip(X, G, (x, g) => x - lr * g);
    s('Run the noise through the layer', 'Y = X W', ['X', 'W'], { Y: [a.Y, 'features of the random inputs'] }, '');
    s('Compare the statistics', 'μ = mean(Y),   σ = std(Y),   L = ‖μ − m‖^2 + ‖σ − d‖^2', ['Y', 'm', 'd'], { μ: [a.m, 'mean of the features'], σ: [a.sd, 'standard deviation of the features'], L: [a.L, 'distance from the statistics of real images', { d: 5 }] }, `L = ${N4(a.L)}`);
    s('Differentiate with respect to the input', 'G = @{∂L}{∂X}', ['μ', 'σ', 'Y', 'W'], { G: [G, 'gradient for each number of the input'] }, 'Back-propagation goes one step further than in training: past the weights, into the data.');
    const X1 = go(X, G); s('Take one step', `X ← X − ${lr} · G`, ['X', 'G'], { X: [X1] }, `L becomes ${N4(st(X1).L)}`, (i, j) => `${N2(X[i][j])} − ${lr} · (${N3(G[i][j])}) = ${N3(X1[i][j])}`);
    let Z = X1; for (let i = 1; i < c.it; i++) Z = go(Z, gr(Z)); const f = st(Z), Y = map(f.Y, v => Math.max(v, 0));
    s('Repeat', 'X ← X − η · @{∂L}{∂X}', ['X'], { X: [Z], μ: [f.m], σ: [f.sd], L: [f.L] }, `${c.it} step${c.it > 1 ? 's' : ''} in total: L = ${N5(f.L)}`);
    s('Calibrate with the synthetic inputs', 's = @{max(ReLU(X W))}{255}', ['X', 'W'], { s: [max(Y) / 255, 'activation scale found without any real image', { d: 5 }] }, `largest activation: ${N3(max(Y))}`);
  }
});

add('adaround', {
  t: 'AdaRound: learn which weights to round up',
  task: 'Rounding to the nearest code is best for each weight alone, not for the output of the layer. AdaRound keeps the grid and learns, for every weight, whether to go down or up. Weights and inputs are real ResNet-18 numbers.',
  ctl: [BITS(4, [4, 3]), IT(600, [1, 100, 600])],
  given: () => ({ W: [VW, 'Weights: 2 output channels × 4 inputs.', {}], X: [VX, 'Six calibration inputs.', {}] }),
  run({ W, X }, c, s) {
    const m = qm(c.b), S = amax(W) / m, lam = 0.2, sig = v => 1 / (1 + Math.exp(-v)), hh = v => clip(sig(v) * 1.2 - 0.1, 0, 1), H = map(mul(T(X), X), v => v / X.length), F = map(W, w => clip(Math.floor(w / S + 1e-9), -m, m)), fr = zip(W, F, (w, f) => Math.max(0, w / S - f)), V0 = map(fr, r => { const p = clip((r + 0.1) / 1.2, 1e-4, 1 - 1e-4); return Math.log(p / (1 - p)); });
    const val = (u, i, j) => S * clip(F[i][j] + u, -m, m), out = D => { const e = sub(D, W); return sum(zip(mul(e, H), e, (a, b) => a * b)); }, reg = V => lam * sum(map(V, v => 1 - Math.abs(2 * hh(v) - 1) ** 2));
    s('Compute the grid', 's = @{max|W|}{2^{b−1} − 1}', ['W'], { s: [S, 'step size; it stays fixed', { d: 5 }] }, `s = ${N5(S)}`);
    s('Round everything down', 'F = ⌊@{W}{s}⌋,   f = @{W}{s} − F', ['W', 's'], { F: [F, 'the lower neighbour of each weight', I(c.b)], f: [fr, 'how far the weight lies towards the upper neighbour'] }, 'Nearest rounding would go up wherever f > 0.5.', { f: (i, j) => `@{${N3(W[i][j])}}{${N5(S)}} − (${n(F[i][j], 0)}) = ${N3(fr[i][j])}` });
    s('Give every weight a soft choice', 'h = clip(1.2 · σ(V) − 0.1, 0, 1),   with V chosen so that h = f', ['f'], { V: [V0, 'the trainable numbers, one per weight'], h: [map(V0, hh), 'soft rounding: 0 is down, 1 is up'] }, 'σ is the logistic function, stretched so that h can reach 0 and 1 exactly.');
    s('Write the loss', 'L_{out} = @{1}{N} ‖(s · (F + h) − W) X^T‖^2,   L_{reg} = λ Σ (1 − |2h − 1|^{β}),   L = L_{out} + L_{reg}', ['F', 'h', 's', 'W', 'X'], { 'L_{out}': [out(map(V0, (v, i, j) => val(hh(v), i, j))), 'error of the layer output', { d: 5 }], 'L_{reg}': [reg(V0), 'penalty (here for β = 2) that is zero only when every h is 0 or 1', { d: 5 }] }, 'At the start Ŵ = W, so the output error is about zero, but the weights are not on the grid yet.');
    let V = V0, mo = map(V0, () => 0), ve = map(V0, () => 0); const lr = 0.03;
    for (let t = 1; t <= c.it; t++) {
      const warm = c.it > 1 && t / c.it <= 0.2, B = 20 - 18 * Math.max(0, (t / c.it - 0.2) / 0.8), eH = mul(sub(map(V, (v, i, j) => val(hh(v), i, j)), W), H);
      const G = map(V, (v, i, j) => { const q = sig(v), raw = q * 1.2 - 0.1, a = Math.abs(2 * hh(v) - 1); return raw <= 0 || raw >= 1 ? 0 : (2 * eH[i][j] * S - (warm ? 0 : 2 * lam * B * a ** (B - 1) * Math.sign(2 * hh(v) - 1))) * 1.2 * q * (1 - q); });
      mo = zip(mo, G, (a, b) => 0.9 * a + 0.1 * b); ve = zip(ve, G, (a, b) => 0.999 * a + 0.001 * b * b); V = map(V, (v, i, j) => v - lr * (mo[i][j] / (1 - 0.9 ** t)) / (Math.sqrt(ve[i][j] / (1 - 0.999 ** t)) + 1e-8));
    }
    s('Train V with Adam', 'V ← V − η · Adam(@{∂L}{∂V}),   β falls from 20 to 2', ['V', 'X', 'W', 's', 'F'], { V: [V], h: [map(V, hh)] }, `after ${c.it} iteration${c.it > 1 ? 's' : ''}. The step size is never trained, only the direction of rounding.`, { h: (i, j) => `V moved from ${N3(V0[i][j])} to ${N3(V[i][j])}, so h = ${N3(hh(V[i][j]))}` });
    const near = map(fr, x => x > 0.5 ? 1 : 0); let up = map(V, v => hh(v) > 0.5 ? 1 : 0); const Dn = map(near, val), Df = map(up, val);
    s('Commit to integers', 'q = F + [h > 0.5]', ['F', 'h'], { q: [map(up, (u, i, j) => clip(F[i][j] + u, -m, m)), 'stored integers; framed cells differ from nearest rounding', { ty: I(c.b), hl: (i, j) => up[i][j] !== near[i][j] }] }, `${sum(zip(up, near, (a, b) => a !== b ? 1 : 0))} of 8 weights are rounded the other way`);
    s('Compare with nearest rounding', 'L_{AdaRound} = @{1}{N} ‖(s · q − W) X^T‖^2', ['q', 's', 'W', 'X'], { 'L_{nearest}': [out(Dn), 'output error of nearest rounding', { d: 4 }], 'L_{AdaRound}': [out(Df), 'output error of the learned rounding', { d: 4 }] }, `weights alone: MSE ${N5(mse(Dn, W))} for nearest, ${N5(mse(Df, W))} for AdaRound`);
  },
  note: 'A learned rounding can only be worse weight by weight, never better. It wins on the output, because errors on correlated inputs can cancel.'
});

add('adaquant', {
  t: 'AdaQuant: let the weights move as well',
  task: 'AdaRound chooses between two neighbours. AdaQuant trains the continuous weight and the step size of one layer, so a weight may move by more than one step if the layer output gets closer.',
  ctl: [BITS(3, [4, 3]), IT(300, [1, 50, 300])],
  given: () => ({ W: [VW, 'Weights: 2 output channels × 4 inputs.', {}], X: [VX, 'Six calibration inputs.', {}] }),
  run({ W, X }, c, s) {
    const m = qm(c.b), S0 = amax(W) / m, Y = mul(W, T(X)), N = X.length, err = D => sub(mul(D, T(X)), Y), L = D => sum(map(err(D), x => x * x)) / N, D0 = fq(W, S0, c.b), G0 = map(mul(err(D0), X), x => 2 * x / N);
    let V = W, S = S0, best = { L: L(D0), V: W, S: S0 };
    for (let t = 0; t < c.it; t++) {
      const q = sq(V, S, c.b), G = map(mul(err(map(q, x => x * S)), X), x => 2 * x / N), gs = sum(zip(G, map(q, (k, i, j) => Math.abs(V[i][j] / S) > m ? k : k - V[i][j] / S), (a, b) => a * b)) / Math.sqrt(8 * m);
      V = zip(V, G, (v, g) => v - 0.002 * g); S = clip(S - 0.0002 * gs, S0 / 4, S0 * 2); const l = L(fq(V, S, c.b)); if (l < best.L) best = { L: l, V, S };
    }
    s('Record the target output', 'Y = W X^T', ['W', 'X'], { Y: [Y, 'what the float layer produces, one column per input'] }, '');
    s('Start from the plain quantizer', 's = @{max|W|}{q_{max}},   V = W', ['W'], { s: [S0, 'step size, trainable', { d: 5 }], V: [W, 'a trainable copy of the weights'] }, `s = ${N5(S0)}`);
    s('Quantize and measure the output error', 'Ŵ = s · clip(round(@{V}{s})),   E = Ŵ X^T − Y', ['V', 's', 'X', 'Y'], { 'Ŵ': [D0, 'quantized weights'], E: [err(D0), 'output error', { d: 2 }] }, `L = @{1}{N} ΣE^2 = ${N4(L(D0))}`);
    s('Pass the gradient straight through the rounding', 'G = @{∂L}{∂V} ≈ @{2}{N} · E X', ['E', 'X'], { G: [G0, 'gradient for the weights: round() is treated as if its slope were 1', { d: 2 }] }, '');
    s('Update weights and step, and repeat', 'V ← V − η · G,   s ← s − η_s · @{∂L}{∂s}', ['V', 's', 'G'], { V: [best.V], s: [best.S] }, `best result within ${c.it} iteration${c.it > 1 ? 's' : ''}`, (i, j) => `moved by ${N4(best.V[i][j] - W[i][j])}, that is ${N2((best.V[i][j] - W[i][j]) / best.S)} steps`);
    s('Compare', 'q = clip(round(@{V}{s})),   L_{AdaQuant} = @{1}{N} ‖s · q X^T − Y‖^2', ['V', 's', 'X', 'Y'], { q: [sq(best.V, best.S, c.b), 'stored integers', I(c.b)], 'L_{nearest}': [L(D0), 'output error of nearest rounding', { d: 4 }], 'L_{AdaQuant}': [best.L, 'output error after training', { d: 4 }] }, '');
  }
});

add('obq', {
  t: 'Optimal Brain Quantizer: fix the cheapest weight, repair the rest, repeat',
  task: 'One row of a layer. Weights are quantized one at a time. After each, the inverse Hessian tells how the remaining float weights should move to make up for the error. OBQ always takes the weight that costs least at that moment.',
  ctl: [BITS(3, [4, 3])],
  given: () => ({ w: [w1, 'Four real weights of one ResNet-18 output channel.', {}], X: [R.X, 'Eight real inputs to those weights.', {}] }),
  run({ w, X }, c, s) {
    const m = qm(c.b), S = amax(w) / m, H = hess(X, 0.01), Q = x => S * clip(rne(x / S), -m, m); let Hi = inv(H), v = w.slice(), left = range(4);
    s('Build the Hessian of the output error', 'H = @{2}{N} X^T X + λI', ['X'], { H: [H, 'how strongly errors on two weights add up in the output', { d: 1 }] }, 'λ is 1 % of the mean diagonal, for stability.');
    s('Invert it, and fix the grid', 'P = H^{−1},   s = @{max|w|}{2^{b−1} − 1},   v = w', ['H', 'w'], { P: [Hi, 'inverse Hessian'], s: [S, 'step size', { d: 4 }], v: [v, 'the row while it is being processed'] }, `s = ${N4(S)}`);
    while (left.length) {
      const cost = range(4).map(i => left.includes(i) ? (Q(v[i]) - v[i]) ** 2 / (2 * Hi[i][i]) : 0), p = left.reduce((a, i) => cost[i] < cost[a] ? i : a, left[0]), e = v[p] - Q(v[p]), P0 = Hi, vp = v, open = left.filter(i => i !== p), r = 5 - left.length, L0 = left;
      v = v.map((x, i) => i === p ? Q(x) : open.includes(i) ? x - P0[i][p] / P0[p][p] * e : x);
      s(`Round ${r}: quantize weight ${p + 1}`, 'c_i = @{(Q(v_i) − v_i)^2}{2 P_{ii}},   p = argmin c,   v ← v − @{P_{:p}}{P_{pp}} (v_p − Q(v_p))', ['v', 'P', 's'], { c: [cost, 'cost of quantizing each remaining weight now; the framed one is taken', { d: 5, hl: (i, j) => j === p }], v: [v, 'the row while it is being processed; framed weights are final', { hl: (i, j) => !open.includes(j) }] }, `v_{${p + 1}}: ${N3(vp[p])} → ${N3(Q(vp[p]))}.  ${open.length ? `The error ${N4(e)} is passed on to the weights that are left` : 'No weight is left to absorb the error'}`, { c: (i, j) => L0.includes(j) ? `@{(${N3(Q(vp[j]))} − (${N3(vp[j])}))^2}{2 · ${N3(P0[j][j])}} = ${N5(cost[j])}` : 'already final', v: (i, j) => j === p ? `Q(${N3(vp[j])}) = ${N3(v[j])}` : open.includes(j) ? `${N3(vp[j])} − @{${N3(P0[j][p])}}{${N3(P0[p][p])}} · (${N4(e)}) = ${N3(v[j])}` : 'already final' });
      Hi = P0.map((q, i) => q.map((x, j) => i === p || j === p ? 0 : x - P0[i][p] * P0[p][j] / P0[p][p])); left = open;
      if (left.length) s(`Remove weight ${p + 1} from the inverse Hessian`, 'P ← P − @{P_{:p} P_{p:}}{P_{pp}}', ['P'], { P: [Hi] }, `row and column ${p + 1} are finished`);
    }
    const loss = u => { const d = u.map((x, i) => x - w[i]); return 0.5 * dot(H.map(r => dot(r, d)), d); }, nq = w.map(Q);
    s('Compare with rounding each weight on its own', 'L_{OBQ} = ½ (v − w)^T H (v − w)', ['v', 'w', 'H'], { 'L_{nearest}': [loss(nq), 'output error of plain rounding', { d: 4 }], 'L_{OBQ}': [loss(v), 'output error after the greedy procedure', { d: 4 }] }, `plain rounding: ${list(nq)}.  OBQ: ${list(v)}`);
  },
  note: 'GPTQ is the same update in a fixed order, which lets every row share one inverse Hessian. That is what makes it affordable for language models.'
});

add('brecq', {
  t: 'BRECQ and QDrop: judge a whole block, and train with half-quantized inputs',
  task: 'A block of two layers. Reconstructing the output of the block lets the second layer make up for errors of the first. BRECQ weights each output by its Fisher information; QDrop randomly keeps some activations in floating point while it trains.',
  ctl: [{ k: 'p', label: 'Activations kept in float', v: 0.5, o: [[0, '0 % (all quantized)'], [0.5, '50 % (QDrop)'], [1, '100 % (weights only)']] }],
  given: () => ({ X: [[[1.0, 0.4], [0.3, 1.2], [0.8, 0.9]], 'Block input: 3 samples × 2 features.', { d: 1 }], 'W_1': [[[0.7, -0.3], [0.2, 0.9]], 'First layer.', { d: 1 }], 'W_2': [[[0.5, 0.4], [-0.6, 0.8]], 'Second layer.', { d: 1 }], g: [[[0.2, -1.1], [0.1, 0.9], [-0.3, 0.6]], 'Gradient of the task loss with respect to the block output.', { d: 1 }] }),
  run({ X, 'W_1': A, 'W_2': B, g }, c, s) {
    const q3 = M => fq(M, amax(M) / 3, 3), relu = M => map(M, x => Math.max(0, x)), H = relu(mul(X, A)), Y = mul(H, B), A3 = q3(A), B3 = q3(B), H3 = relu(mul(X, A3)), hs = max(H) / 7, Hq = map(H3, x => hs * clip(rne(x / hs), 0, 7)), M = map([[1, 0], [0, 1], [1, 0]], x => c.p === 0 ? 0 : c.p === 1 ? 1 : x), Hm = map(M, (k, i, j) => k ? H3[i][j] : Hq[i][j]), Yq = mul(Hm, B3), E = sub(Yq, Y), F = map(g, x => x * x);
    s('Record the float output of the block', 'H = ReLU(X W_1),   Y = H W_2', ['X', 'W_1', 'W_2'], { H: [H, 'activation between the two layers'], Y: [Y, 'target'] }, '');
    s('Give every output a weight', 'F = g^2', ['g'], { F: [F, 'diagonal Fisher information: outputs with a large gradient matter more', { d: 2 }] }, '', (i, j) => `(${n(g[i][j], 1)})^2 = ${N2(F[i][j])}`);
    s('Quantize the weights of the block', 'Ŵ_1 = quant(W_1),   Ŵ_2 = quant(W_2),   both with 3 bits', ['W_1', 'W_2'], { 'Ŵ_1': [A3, '3-bit first layer'], 'Ŵ_2': [B3, '3-bit second layer'] }, '');
    s('Quantize the activation', 'H_w = ReLU(X Ŵ_1),   Ĥ = s_h · round(@{H_w}{s_h})', ['X', 'Ŵ_1'], { 'H_w': [H3, 'activation with quantized weights'], 'Ĥ': [Hq, 'the same, quantized to 3 bits'] }, `s_h = ${N4(hs)}`);
    s('Mix the two at random', 'H̃ = m ⊙ H_w + (1 − m) ⊙ Ĥ', ['H_w', 'Ĥ'], { m: [M, 'random mask, drawn again in every iteration; 1 keeps the float value', 'bool'], 'H̃': [Hm, 'activation used while the rounding is trained'] }, 'Training on mixtures makes the result less sensitive to the exact activation error, which is different on test data.', { 'H̃': (i, j) => M[i][j] ? `kept in float: ${N3(H3[i][j])}` : `quantized: ${N3(Hq[i][j])}` });
    s('Compute the block loss', 'E = H̃ Ŵ_2 − Y,   L = @{1}{N} Σ F ⊙ E^2', ['H̃', 'Ŵ_2', 'Y', 'F'], { E: [E, 'output error'], L: [sum(zip(map(E, x => x * x), F, (a, b) => a * b)) / X.length, 'Fisher-weighted reconstruction error', { d: 5 }] }, `Without the weights it would be ${N5(sum(map(E, x => x * x)) / X.length)}.  Its gradient trains the rounding of both layers together, as in AdaRound.`, (i, j) => `${N3(Yq[i][j])} − (${N3(Y[i][j])}) = ${N3(E[i][j])}, counted with weight ${N2(F[i][j])}`);
  }
});

add('seqmse', {
  t: 'Sequential MSE: choose each scale by the layer output',
  task: 'A weight-only MSE search never sees the data. Sequential MSE scores each candidate scale by the error of the layer output, layer after layer, and each layer already receives the quantized output of the one before.',
  ctl: [BITS(4, [4, 3])],
  given: () => ({ w: [w1, 'One output channel with four real ResNet-18 weights.', {}], X: [VX, 'Its inputs, as produced by the layers already quantized.', {}] }),
  run({ w, X }, c, s) {
    const rs = [1, .95, .9, .85, .8, .75, .7, .65, .6, .5], ss = rs.map(r => r * amax(w) / qm(c.b)), y = X.map(r => dot(r, w)), D = ss.map(S => fq(w, S, c.b)), ew = D.map(d => mse(d, w)), ey = D.map(d => mean(X.map((r, i) => (dot(r, d) - y[i]) ** 2))), kw = ew.indexOf(Math.min(...ew)), ky = ey.indexOf(Math.min(...ey)), cl = rs.map(N2);
    s('Record the target output', 'y = X w', ['X', 'w'], { y: [y, 'float output for each sample'] }, '', (i, j) => `${X[j].map((x, k) => `(${N3(x)})(${N3(w[k])})`).join(' + ')} = ${N3(y[j])}`);
    s('List the candidate scales', 's_k = ρ_k · @{max|w|}{2^{b−1} − 1}', ['w'], { 's_k': [ss, 'candidates, labelled with ρ', { d: 4, c: cl }] }, `ρ from 1 down to 0.5, ${rs.length} candidates`);
    s('Quantize with each candidate', 'D_k = s_k · clip(round(@{w}{s_k}))', ['w', 's_k'], { D: [D, 'one row of quantized weights per candidate', { r: cl }] }, '', (i, j) => `${N4(ss[i])} · round(${N3(w[j] / ss[i])}) → ${N3(D[i][j])}`);
    s('Score by the output, not by the weight', 'e_{out} = mean((X D_k^T − y)^2)', ['X', 'D', 'y'], { 'e_{out}': [ey, 'output error of each candidate; the framed one is chosen', { d: 4, c: cl, hl: (i, j) => j === ky }], 'e_{w}': [ew, 'weight error, for comparison', { d: 4, c: cl, hl: (i, j) => j === kw }] }, `the output prefers ρ = ${cl[ky]}, the weight alone prefers ρ = ${cl[kw]}`);
    s('Keep the scale and hand on the quantized output', 's = s_k[argmin e_{out}],   x_{next} = X D_{k*}^T', ['D', 'X', 's_k', 'e_{out}'], { s: [ss[ky], 'chosen scale', { d: 5 }], 'x_{next}': [X.map(r => dot(r, D[ky])), 'input for the search in the next layer'] }, `output error ${N4(ey[ky])}; min–max gives ${N4(ey[0])}`);
  }
});

add('adascale', {
  t: 'AdaScale: refine the range by gradient descent',
  task: 'Start from the scale that a search found, then treat it as a trainable number and follow the gradient of the output error for a while.',
  ctl: [BITS(4, [4, 3]), IT(40, [1, 40, 200])],
  given: () => ({ w: [w1, 'One output channel with four real weights.', {}], X: [VX, 'Its inputs.', {}] }),
  run({ w, X }, c, s) {
    const m = qm(c.b), y = X.map(r => dot(r, w)), S0 = amax(w) / m, f = S => { const q = w.map(v => clip(rne(v / S), -m, m)), d = q.map(k => k * S), e = X.map((r, i) => dot(r, d) - y[i]), ds = q.map((k, i) => Math.abs(rne(w[i] / S)) > m ? k : k - w[i] / S), gw = d.map((_, j) => 2 * mean(X.map((r, i) => e[i] * r[j]))); return { q, d, e, L: mean(e.map(v => v * v)), ds, gw, g: dot(gw, ds) }; }, a = f(S0);
    s('Quantize with the starting scale', 's = @{max|w|}{q_{max}},   ŵ = s · clip(round(@{w}{s}))', ['w'], { s: [S0, 'trainable step size', { d: 5 }], 'ŵ': [a.d, 'quantized weights'] }, `s = ${N5(S0)}`);
    s('Measure the output error', 'e = X (ŵ − w),   L = mean(e^2)', ['X', 'ŵ', 'w'], { e: [a.e, 'error for each sample', { d: 4 }], L: [a.L, 'loss', { d: 5 }] }, `L = ${N5(a.L)}`);
    s('Differentiate the quantizer with respect to its step', 'd_i = @{∂ŵ_i}{∂s} = round(@{w_i}{s}) − @{w_i}{s}   (±q_{max} if clipped)', ['w', 's'], { d: [a.ds, 'how each quantized weight reacts to a larger step'] }, '', (i, j) => `${n(a.q[j], 0)} − (${N3(w[j] / S0)}) = ${N3(a.ds[j])}`);
    s('Chain the two', 'g = @{∂L}{∂ŵ} = @{2}{N} X^T e,   g_s = @{∂L}{∂s} = Σ_i g_i · d_i', ['e', 'X', 'd'], { g: [a.gw, 'gradient for each quantized weight', { d: 4 }], 'g_s': [a.g, 'gradient for the step size', { d: 4 }] }, `g_s = ${N4(a.g)}, so the step should ${a.g > 0 ? 'shrink' : 'grow'}`);
    let S = S0, b = { S: S0, L: a.L }; for (let i = 0; i < c.it; i++) { S = clip(S - Math.sign(f(S).g) * S0 * 0.002, S0 * 0.3, S0 * 1.5); const l = f(S).L; if (l < b.L) b = { S, L: l }; }
    s('Step, repeat, keep the best', 's ← s − η · sign(g_s)', ['s', 'g_s'], { s: [b.S], 'ŵ': [f(b.S).d], L: [b.L] }, `after ${c.it} iteration${c.it > 1 ? 's' : ''}: s = ${N5(b.S)},  L = ${N5(b.L)}`);
  }
});

add('vitptq', {
  t: 'Attention maps in a vision transformer: two step sizes, or a logarithm',
  task: 'After softmax most values are close to 0 and a few are close to 1. A uniform grid that reaches 1 rounds most of the row to zero. PTQ4ViT combines a fine and a coarse range; RepQ-ViT and others use a logarithmic grid.',
  ctl: [BITS(4, [4, 6, 8])],
  given: () => ({ Z: [[[4.2, 0.3, -0.5, 0.9, 0.1, -1.0], [0.4, 0.9, 0.7, 0.2, 1.1, 0.5]], 'Attention logits of two query patches over six keys.', { d: 1 }] }),
  run({ Z }, c, s) {
    const A = Z.map(softmax), qx = 2 ** c.b - 1, u = map(A, a => rne(a * qx) / qx), hq = 2 ** (c.b - 1), s1 = 1 / 2 ** (c.b + 1), lim = hq * s1, small = a => rne(a / s1) < hq;
    s('Softmax', 'A = softmax(Z)', ['Z'], { A: [A, 'attention weights; each row sums to 1', { d: 4 }] }, `smallest ${N4(min(A))}, largest ${N4(max(A))}`, (i, j) => `@{e^{${n(Z[i][j], 1)}}}{Σ e^{Z}} = @{${N3(Math.exp(Z[i][j]))}}{${N3(sum(Z[i].map(Math.exp)))}} = ${N4(A[i][j])}`);
    s('Uniform grid, for comparison', 'A_u = @{round(A · (2^b − 1))}{2^b − 1}', ['A'], { 'A_u': [u, 'one step size for all values', { d: 4 }] }, `step ${N4(1 / qx)}.  ${flat(u).filter(x => x === 0).length} of 12 weights become 0.`);
    const tw = map(A, a => small(a) ? s1 * rne(a / s1) : clip(rne(a * hq), 1, hq) / hq), e = map(A, a => clip(rne(-Math.log2(a)), 0, qx)), lg = map(e, k => 2 ** -k);
    s('Twin uniform: a fine range for small values, a coarse one for large', 'A_t = s_r · round(@{A}{s_r}),   s_1 = 2^{−(b+1)} for small values, s_2 = 2^{−(b−1)} for the others', ['A'], { r: [map(A, a => small(a) ? 1 : 2), 'which range each value falls in; one bit of the code', 'int32'], 'A_t': [tw, 'twin-uniform result', { d: 4 }] }, `s_1 = ${N5(s1)} up to ${N3(lim)},  s_2 = ${N4(1 / hq)}`, { 'A_t': (i, j) => `${N4(A[i][j])}, range ${small(A[i][j]) ? 1 : 2} → ${N4(tw[i][j])}` });
    s('Logarithm: store the exponent', 'k = clip(round(−log_2 A), 0, 2^b − 1),   A_l = 2^{−k}', ['A'], { k: [e, 'stored code. Multiplying by A_l is a right shift by k', U(c.b)], 'A_l': [lg, 'log-quantized attention', { d: 4 }] }, '', { 'A_l': (i, j) => `−log_2 ${N4(A[i][j])} = ${N2(-Math.log2(A[i][j]))} → ${e[i][j]},  2^{−${e[i][j]}} = ${N4(lg[i][j])}` });
    const re = B => mean(zip(B, A, (b, a) => Math.abs(b - a) / a)), cc = ['uniform', 'twin', 'log2'];
    s('Compare', 'relative = mean(@{|Â − A|}{A}),   squared = mean((Â − A)^2)', ['A', 'A_u', 'A_t', 'A_l'], { relative: [[re(u), re(tw), re(lg)], 'mean relative error', { c: cc }], squared: [[mse(u, A), mse(tw, A), mse(lg, A)], 'mean squared error', { d: 6, c: cc }] }, 'Relative error shows what happens to the many small values, squared error what happens to the few large ones.');
  }
});

const LY = ['stem', 'stage 1', 'stage 2', 'head'];
add('hawq', {
  t: 'Hessian-aware bit allocation: spend bits where the loss is curved',
  task: 'Four layers of a small CNN. HAWQ-V2 scores a layer by the mean curvature of the loss times the quantization error of its weights, and picks the bit-widths that minimise the total under a size limit.',
  ctl: [{ k: 'bud', label: 'Average bits allowed', v: 6, o: [[4.5, '4.5'], [5, '5'], [6, '6'], [7, '7']] }],
  given: () => ({ N: [[2, 10, 30, 8], 'Number of weights in each layer, in thousands.', { ty: 'count', c: LY }], h: [[9.1, 1.6, 0.4, 2.3], 'Mean Hessian trace of each layer, from Hutchinson’s estimator.', { d: 1, c: LY }], r: [[0.9, 0.6, 0.35, 0.7], 'Largest weight of each layer.', { d: 2, c: LY }] }),
  run({ N, h: tr, r }, c, s) {
    const bs = [8, 6, 4], L = N.length, rl = bs.map(b => b + ' bit'), d2 = bs.map(b => r.map((v, i) => N[i] * 1000 * (v / qm(b)) ** 2 / 12)), Om = d2.map(row => row.map((v, i) => v * tr[i])), tot = sum(N);
    s('Estimate the weight perturbation at every bit-width', 'δ_{b,l} = @{N}{12} · (@{r}{2^{b−1} − 1})^2', ['N', 'r'], { δ: [d2, 'expected squared rounding error of the whole layer', { d: 4, r: rl, c: LY }] }, 'Uniform rounding error has variance s^2/12.', (i, j) => `${N[j]}000 · @{(${N2(r[j])}/${qm(bs[i])})^2}{12} = ${N4(d2[i][j])}`);
    s('Multiply by the curvature', 'Ω_{b,l} = h_l · δ_{b,l}', ['δ', 'h'], { Ω: [Om, 'predicted increase of the loss', { d: 3, r: rl, c: LY }] }, '', (i, j) => `${n(tr[j], 1)} · ${N4(d2[i][j])} = ${N3(Om[i][j])}`);
    s('Write the limit', 'B = target · Σ_l N_l,   and Σ_l b_l · N_l ≤ B', ['N'], { B: [c.bud * tot, 'size limit in kilobits', { d: 0 }] }, `B = ${c.bud} · ${tot} thousand = ${n(c.bud * tot, 0)} kbit`);
    let best = null, cnt = 0; const rec = (i, p, w, o) => { if (w > c.bud * tot + 1e-9) return; if (i === L) { cnt++; if (!best || o < best.o) best = { p, w, o }; return; } bs.forEach((b, k) => rec(i + 1, p.concat(k), w + b * N[i], o + Om[k][i])); }; rec(0, [], 0, 0);
    s('Solve the integer programme', 'b = argmin Σ_l Ω_{b,l}   subject to   Σ_l b_l · N_l ≤ B', ['Ω', 'B', 'N'], { b: [best.p.map(k => bs[k]), 'chosen bit-width of every layer', { ty: 'int32', c: LY }], 'Ω_{mixed}': [best.o, 'predicted loss increase'] }, `${cnt} of ${3 ** L} assignments fit.  The best uses ${n(best.w, 0)} kbit, ${N2(best.w / tot)} bits per weight on average.`);
    const k = bs.findIndex(b => b <= c.bud), uo = sum(Om[k]);
    s('Compare with one bit-width for all', 'Ω_{uniform} = Σ_l Ω_{b,l}   for the largest b that fits', ['Ω', 'B'], { 'Ω_{uniform}': [uo, 'loss increase with the same width everywhere'] }, `mixed ${N3(best.o)} against ${N3(uo)} at ${bs[k]} bits everywhere`);
  }
});

const LQ = ['conv1', 'conv2', 'depthwise'], BQ = ['8 bit', '6 bit', '4 bit'];
add('autoq', {
  t: 'Searching for bit-widths: propose, measure, reward',
  task: 'HAQ lets an agent propose a bit-width for every layer and asks the target chip for the latency. Here the search is greedy so that each move can be followed: always take the change with the best ratio of time saved to accuracy lost.',
  ctl: [{ k: 'T', label: 'Latency limit', v: 7, o: [[6, '6 ms'], [7, '7 ms'], [9, '9 ms']] }],
  given: () => ({ t: [[[4, 3.2, 2.1], [3, 2.1, 1.4], [2.6, 2.5, 2.4]], 'Latency in ms of each layer at each bit-width (example figures).', { d: 1, r: LQ, c: BQ }], a: [[[0, 0.2, 1.4], [0, 0.1, 0.5], [0, 0.9, 3.8]], 'Accuracy lost, in points, when only that layer uses that bit-width (example figures).', { d: 1, r: LQ, c: BQ }] }),
  run({ t, a }, c, s) {
    const bs = [8, 6, 4], lat = q => sum(q.map((k, i) => t[i][k])), los = q => sum(q.map((k, i) => a[i][k])); let p = t.map(() => 0), g = 0;
    s('Start with every layer at 8 bits', 'b = 8 for every layer,   T = Σ_l t[l, b_l]', ['t', 'a'], { b: [p.map(k => bs[k]), 'current assignment', { ty: 'int32', c: LQ }], T: [lat(p), 'total latency in ms', { d: 1 }], A: [los(p), 'accuracy lost so far, in points', { d: 1 }] }, `limit ${c.T} ms`);
    while (lat(p) > c.T + 1e-9 && g++ < 8) {
      const sc = t.map((r, i) => range(3).map(k => k > p[i] ? (t[i][p[i]] - t[i][k]) / (a[i][k] - a[i][p[i]] + 0.05) : 0)); let bi = 0, bk = 0; sc.forEach((r, i) => r.forEach((v, k) => { if (v > sc[bi][bk]) { bi = i; bk = k; } })); if (!sc[bi][bk]) break; const o = p; p = p.slice(); p[bi] = bk;
      s(`Move ${g}: ${LQ[bi]} to ${bs[bk]} bits`, 'R = @{time saved, from t}{accuracy lost, from a, + 0.05},   b ← the move with the largest R', ['t', 'a', 'b'], { R: [sc, 'reward of every move that is still possible; the framed one is taken', { d: 2, r: LQ, c: BQ, hl: (i, j) => i === bi && j === bk }], b: [p.map(k => bs[k])], T: [lat(p)], A: [los(p)] }, `best reward ${N2(sc[bi][bk])};  latency now ${n(lat(p), 1)} ms`, (i, j) => j > o[i] ? `@{${n(t[i][o[i]], 1)} − ${n(t[i][j], 1)}}{${n(a[i][j], 1)} − ${n(a[i][o[i]], 1)} + 0.05} = ${N2(sc[i][j])}` : 'not a reduction');
    }
    s('Stop at the limit', 'ok = [T ≤ limit]', ['b', 'T'], { ok: [lat(p) <= c.T + 1e-9 ? 1 : 0, '1 if the limit is met', 'bool'] }, `b = (${p.map(k => bs[k]).join(', ')}),  ${n(lat(p), 1)} ms,  about ${n(los(p), 1)} points lost`);
  },
  note: 'The depthwise layer hardly gets faster with fewer bits and loses the most accuracy. A search that counts only model size would not know this; one that asks the chip does.'
});
})();
