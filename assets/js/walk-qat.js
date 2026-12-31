/* walk-qat.js: quantization-aware training, low-precision formats and odd bit-widths. Loaded by walk.js; the same file in every guide that uses it. */
(function () {
'use strict';
const WALK = typeof module !== 'undefined' && module.exports ? require('./walk.js') : window.WALK;
const { map, zip, flat, sum, mean, max, amax, mse, T, dot, mul, range, clip, rne, n, sq, fq, fp8, fp4, fp16, softmax } = WALK.h, add = WALK.add;
const I = b => 'int' + b, U = b => 'uint' + b, N1 = x => n(x, 1), N2 = x => n(x, 2), N3 = x => n(x, 3), N4 = x => n(x, 4), N5 = x => n(x, 5), qm = b => 2 ** (b - 1) - 1;
const BITS = (v, l) => ({ k: 'b', label: 'Bits', v, o: l.map(x => [x, x + ' bits']) });
const sub = (A, B) => zip(A, B, (x, y) => x - y);

add('amp', {
  t: 'Automatic mixed precision: scale the loss so that small gradients survive',
  task: 'Matrix products run in FP16, the weights stay in FP32. FP16 cannot store numbers below about 6·10^{−8}, so the loss is multiplied by a large factor before the backward pass, and the gradients are divided by it afterwards.',
  ctl: [{ k: 'S', label: 'Loss scale', v: 65536, o: [[1, '1 (none)'], [1024, '1,024'], [65536, '65,536'], [2 ** 30, '1,073,741,824 (too large)']] }],
  given: () => ({ w: [[0.8, -0.3, 1.1, 0.05], 'Master weights in FP32.', { d: 4 }], g: [[2e-8, -2.2e-6, 9e-5, -1.4e-8], 'The true gradients.', { d: 9, fix: 1 }] }),
  run({ w, g }, c, s) {
    const g1 = g.map(v => v * c.S), f = g1.map(fp16), bad = f.some(v => !isFinite(v)), u = f.map(v => v / c.S), lr = 100;
    s('What FP16 would keep without scaling', 'g_{16} = fp16(g)', ['g'], { 'g_{16}': [g.map(fp16), 'gradients rounded to half precision', { ty: 'fp16', d: 9 }] }, `${g.filter(v => fp16(v) === 0).length} of 4 gradients become exactly 0`);
    s('Multiply the loss by S', 'g_S = S · g', ['g'], { S: [c.S, 'loss scale', { d: 0 }], 'g_S': [g1, 'gradients as the backward pass now produces them', { d: 5 }] }, `S = ${n(c.S, 0)}`);
    s('Store them in FP16', 'ĝ_S = fp16(g_S)', ['g_S'], { 'ĝ_S': [f, 'scaled gradients in half precision', { ty: 'fp16', d: 5 }] }, 'FP16 ends at 65,504. Anything larger becomes infinite.');
    s('Look for overflow', 'ok = all values of ĝ_S are finite', ['ĝ_S'], { ok: [bad ? 0 : 1, 'whether this step can be used', 'bool'] }, bad ? 'An infinity was found: the step is skipped and S is halved.' : 'All values are finite. After 2,000 clean steps in a row, S is doubled.');
    if (bad) s('Skip the step', 'w stays,   S ← @{S}{2}', ['w', 'ok'], { S: [c.S / 2] }, 'One lost step is cheaper than a broken model.');
    else {
      s('Undo the scale in FP32', 'g_{32} = @{ĝ_S}{S}', ['ĝ_S', 'S'], { 'g_{32}': [u, 'gradients for the optimizer', { d: 9 }] }, '');
      s('Update the master weights', 'w ← w − η · g_{32}', ['w', 'g_{32}'], { w: [w.map((v, i) => v - lr * u[i]), null, { d: 7 }] }, `η = ${lr} here, so that the change can be seen`, (i, j) => `${N4(w[j])} − ${lr} · (${n(u[j], 9)}) = ${n(w[j] - lr * u[j], 7)}`);
    }
  }
});

add('qat', {
  t: 'Quantization-aware training: one step with fake quantization',
  task: 'The forward pass uses rounded weights, the backward pass pretends that the rounding was not there, and the update goes to a float copy. A small classifier with two classes takes one step on one image.',
  ctl: [BITS(3, [4, 3, 2]), { k: 'lr', label: 'Learning rate', v: 0.5, o: [[0.1, '0.1'], [0.5, '0.5'], [1, '1']] }],
  given: () => ({ W: [[[0.62, -0.31, 0.18], [-0.44, 0.27, 0.09]], 'Float weights: 2 classes × 3 features. They exist only during training.', { d: 2 }], x: [[0.9, -0.5, 1.4], 'Features of one training image.', { d: 1 }], y: [[0, 1], 'Its label, one-hot: class 2.', { ty: 'int32', fix: 1 }] }),
  run({ W, x, y }, c, s) {
    const m = qm(c.b), S = amax(W) / m, q = sq(W, S, c.b), D = map(q, v => v * S), z = D.map(r => dot(r, x)), p = softmax(z), L = -Math.log(p[y.indexOf(1)]), G = p.map((v, i) => x.map(u => (v - y[i]) * u)), W2 = zip(W, G, (w, g) => w - c.lr * g), S2 = amax(W2) / m, q2 = sq(W2, S2, c.b);
    s('Compute the scale', 's = @{max|W|}{2^{b−1} − 1}', ['W'], { s: [S, 'step size of this forward pass', { d: 5 }] }, `s = @{${N3(amax(W))}}{${m}} = ${N5(S)}`);
    s('Fake-quantize the weights', 'q = clip(round(@{W}{s})),   Ŵ = s · q', ['W', 's'], { q: [q, 'integers that deployment would store', I(c.b)], 'Ŵ': [D, 'the same values as floats: quantized in value, float32 in memory'] }, '', { 'Ŵ': (i, j) => `${N5(S)} · round(${N3(W[i][j] / S)}) = ${N3(D[i][j])}` });
    s('Forward pass', 'z = Ŵ x,   p = softmax(z)', ['Ŵ', 'x'], { z: [z, 'logits'], p: [p, 'predicted probabilities'] }, '', (i, j) => `${D[j].map((w, k) => `(${N3(w)})(${N1(x[k])})`).join(' + ')} = ${N3(z[j])}`);
    s('Loss', 'L = −Σ_i y_i ln p_i', ['p', 'y'], { L: [L, 'cross-entropy', { d: 4 }] }, `L = ${N4(L)}`);
    s('Backward to the quantized weights', 'G = @{∂L}{∂Ŵ} = (p − y) x^T', ['p', 'y', 'x'], { G: [G, 'gradient at Ŵ'] }, '', (i, j) => `(${N3(p[i])} − ${y[i]}) · ${N1(x[j])} = ${N3(G[i][j])}`);
    s('Straight-through: hand the gradient to the float weights', 'G_W = G ⊙ [|@{W}{s}| ≤ q_{max}]', ['G', 'W', 's'], { 'G_W': [G, 'gradient at W. The slope of round() is 0 almost everywhere and is replaced by 1'] }, 'Weights beyond the clip would get no gradient. Here the scale covers every weight, so all of it passes.');
    s('Update the float copy', 'W ← W − η · G_W', ['W', 'G_W'], { W: [W2] }, `η = ${c.lr}`, (i, j) => `${N3(W[i][j])} − ${c.lr} · (${N3(G[i][j])}) = ${N3(W2[i][j])}`);
    s('Quantize again for the next step', 's = @{max|W|}{q_{max}},   q = round(@{W}{s})', ['W'], { s: [S2], q: [q2] }, `${sum(zip(q2, q, (a, b) => a !== b ? 1 : 0))} of 6 integers changed. Small updates collect in W until a code flips.`);
  }
});

add('lsq', {
  t: 'LSQ: learn the step size together with the weights',
  task: 'The step size becomes a parameter with its own gradient. For a weight inside the range that gradient is the rounding error in units of steps; for a clipped weight it is the outermost code.',
  ctl: [BITS(3, [4, 3, 2])],
  given: () => ({ w: [[0.62, -0.31, 0.18, -0.44, 1.5, 0.09], 'Weights of a layer.', { d: 2 }], g: [[0.4, -0.2, 0.1, 0.3, -0.5, 0.2], 'Gradient of the loss at the quantized weights, from the usual backward pass.', { d: 1 }] }),
  run({ w, g }, c, s) {
    const m = qm(c.b), N = w.length, S = 2 * mean(w.map(Math.abs)) / Math.sqrt(m), v = w.map(x => x / S), inr = v.map(x => x > -m - 1 && x < m), q = v.map(x => clip(rne(x), -m - 1, m)), ds = q.map((k, i) => inr[i] ? k - v[i] : k), k = 1 / Math.sqrt(N * m), G = k * dot(g, ds), S2 = S - 0.1 * G;
    s('Initialise the step from the weights', 's = @{2 · mean|w|}{√q_{max}}', ['w'], { s: [S, 'trainable step size', { d: 5 }] }, `s = @{2 · ${N4(mean(w.map(Math.abs)))}}{√${m}} = ${N5(S)}`);
    s('Quantize', 'q = clip(round(@{w}{s}), −2^{b−1}, 2^{b−1} − 1),   ŵ = s · q', ['w', 's'], { q: [q, 'codes; framed ones are clipped', { ty: I(c.b), hl: (i, j) => !inr[j] }], 'ŵ': [q.map(x => x * S), 'weights used in the forward pass'] }, '', (i, j) => `${N2(w[j])} / ${N5(S)} = ${N3(v[j])} → ${n(q[j], 0)}`);
    s('Differentiate with respect to the step', 'd = round(@{w}{s}) − @{w}{s}  inside,   d = q  if clipped', ['w', 's', 'q'], { d: [ds, 'sensitivity ∂ŵ/∂s of each quantized weight'] }, '', (i, j) => inr[j] ? `${n(q[j], 0)} − (${N3(v[j])}) = ${N3(ds[j])}` : `clipped, so ${n(q[j], 0)}`);
    s('Chain with the loss, and scale', 'g_s = @{1}{√(N · q_{max})} · Σ_i g_i · d_i', ['g', 'd'], { 'g_s': [G, 'gradient of the step, scaled to the size of a weight gradient', { d: 5 }] }, `@{1}{√(${N} · ${m})} · ${N4(dot(g, ds))} = ${N5(G)}`);
    s('Update the step', 's ← s − η · g_s', ['s', 'g_s'], { s: [S2] }, `η = 0.1: s ${S2 > S ? 'grows' : 'shrinks'} from ${n(S, 6)} to ${n(S2, 6)}`);
    s('Update the weights, straight through', 'w ← w − η · g · [not clipped]', ['w', 'g'], { w: [w.map((x, i) => inr[i] ? x - 0.1 * g[i] : x), null, { d: 3 }] }, 'LSQ+ adds a trainable offset for asymmetric activations.', (i, j) => inr[j] ? `${N2(w[j])} − 0.1 · (${N1(g[j])}) = ${N3(w[j] - 0.1 * g[j])}` : 'clipped: no gradient');
  }
});

add('pact', {
  t: 'PACT: learn where the ReLU should stop',
  task: 'A ReLU has no upper end, which is bad for a quantizer. PACT clips the activation at a trainable value α. The clipped activations send their gradient to α, and a penalty pulls α down.',
  ctl: [BITS(2, [4, 3, 2]), { k: 'lam', label: 'Penalty λ', v: 0.1, o: [[0, '0'], [0.1, '0.1'], [0.5, '0.5']] }],
  given: () => ({ x: [[-0.7, 0.4, 1.3, 2.9, 0.8, 4.1], 'Pre-activations.', { d: 1 }], α: [2.5, 'Current clip.', { d: 2 }], g: [[0.3, 0.1, -0.2, -0.6, 0.2, -0.4], 'Gradient of the loss at the activation output.', { d: 1 }] }),
  run({ x, α: a, g }, c, s) {
    const k = 2 ** c.b - 1, y = x.map(v => clip(v, 0, a)), S = a / k, q = y.map(v => rne(v / S)), d = x.map(v => v >= a ? 1 : 0), ga = dot(g, d) + 2 * c.lam * a;
    s('Clip at α', 'y = clip(x, 0, α)', ['x', 'α'], { y: [y, 'activation between 0 and α', { d: 2 }] }, `α = ${N2(a)}`, (i, j) => `clip(${N1(x[j])}, 0, ${N2(a)}) = ${N2(y[j])}`);
    s('Quantize', 's = @{α}{2^b − 1},   q = round(@{y}{s}),   ŷ = s · q', ['y', 'α'], { s: [S, 'step size; it follows α', { d: 4 }], q: [q, 'codes', U(c.b)], 'ŷ': [q.map(v => v * S), 'quantized activation'] }, `s = ${N4(S)}`, (i, j) => `round(@{${N2(y[j])}}{${N4(S)}}) = ${q[j]}`);
    s('Gradient for the clip', 'm = @{∂ŷ}{∂α} = 1 if x ≥ α, else 0', ['x', 'α'], { m: [d, 'which activations are clipped', 'bool'] }, `${sum(d)} clipped`);
    s('Sum it up, with the penalty', 'g_α = Σ_i g_i · m_i + 2λα', ['g', 'm', 'α'], { 'g_α': [ga, 'gradient of α'] }, `${N3(dot(g, d))} + ${N3(2 * c.lam * a)} = ${N3(ga)}`);
    s('Update α', 'α ← α − η · g_α', ['α', 'g_α'], { α: [a - 0.1 * ga, null, { d: 3 }] }, `η = 0.1: α ${ga < 0 ? 'rises, to clip less' : 'falls, for finer steps'}`);
    s('Pass the rest of the gradient on', 'g_x = g · [0 < x < α]', ['g', 'x'], { 'g_x': [g.map((v, i) => x[i] > 0 && x[i] < a ? v : 0), 'gradient that continues to the layer before', { d: 1 }] }, 'Clipped and negative inputs receive none.');
  }
});

add('dampen', {
  t: 'Oscillation: a weight that cannot settle, and how to calm it',
  task: 'If the best value of a weight lies between two codes, straight-through training makes it jump from one to the other for ever. Dampening pulls the float weight towards the middle of its bin; freezing fixes weights that jump too often.',
  ctl: [{ k: 'lam', label: 'Dampening λ', v: 0, o: [[0, '0 (none)'], [0.5, '0.5'], [2, '2']] }],
  given: () => ({ w: [0.21, 'Float weight at the start.', { d: 2 }], a: [0.32, 'The value the loss would like.', { d: 2 }], s: [0.2, 'Step size, so the codes stand for … 0, 0.2, 0.4 …', { d: 1 }] }),
  run({ w, a, s: S }, c, s) {
    const lr = 0.3, q0 = rne(w / S) * S, g0 = 2 * (q0 - a), d0 = 2 * c.lam * (w - q0), tw = [], tq = []; let v = w; for (let i = 0; i < 12; i++) { const q = rne(v / S) * S; tw.push(v); tq.push(q); v -= lr * (2 * (q - a) + 2 * c.lam * (v - q)); }
    const cc = range(12).map(i => 't = ' + i), fl = sum(tq.map((q, i) => i && Math.abs(q - tq[i - 1]) > 1e-9 ? 1 : 0)), f = fl / 11, cnt = {}; tq.forEach(q => { const k = q.toFixed(6); cnt[k] = (cnt[k] || 0) + 1; }); const top = +Object.keys(cnt).sort((p, q) => cnt[q] - cnt[p])[0];
    s('Quantize', 'ŵ = s · round(@{w}{s})', ['w', 's'], { 'ŵ': [q0, 'value used in the forward pass'] }, `ŵ = ${S} · round(${N3(w / S)}) = ${N3(q0)}`);
    s('Gradient of the loss, straight through', 'L = (ŵ − a)^2,   g = 2(ŵ − a)', ['ŵ', 'a'], { g: [g0, 'gradient handed to w'] }, `g = 2 · (${N3(q0)} − ${N3(a)}) = ${N3(g0)}`);
    s('Add the dampening force', 'd = 2λ(w − ŵ)', ['w', 'ŵ'], { d: [d0, 'pull towards the centre of the bin'] }, `λ = ${c.lam}: d = ${N3(d0)}`);
    s('Update and repeat', 'w_{t+1} = w_t − η · (g + d),   ŵ_t = s · round(@{w_t}{s})', ['w', 'g', 'd'], { 'w_t': [tw, 'float weight over 12 steps', { c: cc }], 'ŵ_t': [tq, 'its quantized value over the same steps', { d: 1, c: cc }] }, `η = ${lr}`);
    s('Count the flips', 'f = @{number of changes of ŵ}{steps}', ['ŵ_t'], { f: [f, 'flip frequency', { d: 2 }] }, `${fl} flips in 11 steps`);
    s('Freeze the weights that flip too often', 'frozen = [f > 0.1],   w ← the more frequent value of ŵ_t', ['f', 'ŵ_t'], { frozen: [f > 0.1 ? 1 : 0, 'whether this weight is frozen', 'bool'], w: [f > 0.1 ? top : v] }, 'BatchNorm statistics are estimated again afterwards, because the flipping had disturbed them.');
  }
});

add('apot', {
  t: 'Powers of two: multiply by shifting',
  task: 'If every weight is a power of two, or a sum of two of them, a multiplication becomes one or two bit shifts. The grid is dense near zero, where most weights are.',
  ctl: [{ k: 'm', label: 'Grid', v: 'apot', o: [['pot', 'Power of two (4 bits)'], ['apot', 'Sum of two powers (4 bits)']] }],
  given: () => ({ w: [[0.62, -0.31, 0.18, -0.95, 0.07, 0.44], 'Weights.', { d: 2 }], x: [24, 'An integer activation.', 'int32'] }),
  run({ w, x }, c, s) {
    const a = amax(w), A = [0, 1, 1 / 4, 1 / 16], B = [0, 1 / 2], L = c.m === 'pot' ? [0, ...range(7).map(k => 2 ** (k - 6))] : [...new Set(A.flatMap(p => B.map(q => p + q)))].sort((p, q) => p - q), lv = L.map(v => v / Math.max(...L)), v = w.map(k => k / a);
    const q = v.map(u => lv.reduce((b, l, i) => Math.abs(l - Math.abs(u)) < Math.abs(lv[b] - Math.abs(u)) ? i : b, 0)), wh = q.map((i, k) => Math.sign(w[k]) * lv[i] * a);
    s('Scale the weights to the unit range', 'α = max|w|,   v = @{w}{α}', ['w'], { α: [a, 'one float factor for the layer', { d: 2 }], v: [v, 'normalised weights'] }, `α = ${N2(a)}`);
    s('Build the grid', c.m === 'pot' ? 'levels = {0, 2^{−6}, 2^{−5}, …, 1}' : 'levels = @{p + r}{1.5},   p in {0, 1, 2^{−2}, 2^{−4}},   r in {0, 2^{−1}}', [], { levels: [lv, 'positive levels; one more bit holds the sign', { d: 4 }] }, `${L.length} levels, up to 1`);
    s('Take the nearest level', 'q = argmin_i |levels_i − |v||,   ŵ = α · sign(w) · levels_q', ['v', 'levels', 'α'], { q: [q, 'index of the level', 'uint3'], 'ŵ': [wh, 'quantized weights'] }, '', { 'ŵ': (i, j) => `|v| = ${N3(Math.abs(v[j]))} → level ${N4(lv[q[j]])} → ŵ = ${N3(wh[j])}` });
    s('Multiply by shifting', c.m === 'pot' ? 'p = x >> k   for the level 2^{−k}' : 'p = (x >> i) + (x >> j)   for the level 2^{−i} + 2^{−j}', ['x', 'q'], { p: [q.map((i, k) => Math.sign(w[k]) * L[i] * x), 'products before the common factor is applied', { d: 3 }] }, `x = ${x}. Real kernels keep a few extra low bits so that the shift does not lose them.`, (i, j) => `${w[j] < 0 ? '−' : ''}${x} · ${N4(L[q[j]])} = ${N3(Math.sign(w[j]) * L[q[j]] * x)}`);
    s('Compare with a uniform 4-bit grid', 'MSE = mean((ŵ − w)^2)', ['w', 'ŵ'], { MSE: [[mse(wh, w), mse(fq(w, a / 7, 4), w)], 'mean squared error', { d: 6, c: ['this grid', 'uniform'] }] }, 'Plain powers of two are very fine near 0 and coarse near 1. Sums of two repair the coarse end.');
  }
});

add('a2q', {
  t: 'A2Q: a weight norm that makes overflow impossible',
  task: 'A small accumulator saves area on an FPGA. If the sum of absolute integer weights of a channel stays below a bound, no input can overflow it. A2Q trains weights that respect that bound.',
  ctl: [{ k: 'P', label: 'Accumulator bits P', v: 16, o: [[12, '12'], [14, '14'], [16, '16'], [20, '20']] }],
  given: () => ({ v: [[0.62, -0.31, 0.18, -0.95, 0.07, 0.44], 'Trainable direction of one channel.', { d: 2 }], s: [0.02, 'Weight step size.', { d: 3 }], N: [8, 'Bits of the unsigned input.', 'int32'] }),
  run({ v, s: S, N }, c, s) {
    const lim = 2 ** (c.P - 1) - 1, B = lim / 2 ** N, l1 = sum(v.map(Math.abs)), g = Math.min(l1, S * B), w = v.map(k => g * k / l1), q = w.map(k => Math.trunc(k / S + Math.sign(k) * 1e-9)), wc = sum(q.map(Math.abs)) * (2 ** N - 1);
    s('Compute the bound on the norm', '‖q‖_1 ≤ B = @{2^{P−1} − 1}{2^N}', ['N'], { B: [B, 'largest allowed sum of absolute integer weights', { d: 2 }] }, `@{2^{${c.P - 1}} − 1}{2^{${N}}} = ${N2(B)}`);
    s('Separate length and direction', 'ℓ = ‖v‖_1,   w = g · @{v}{ℓ}', ['v'], { ℓ: [l1, 'the norm ‖v‖_1 of the free parameters'] }, `‖v‖_1 = ${N3(l1)}`);
    s('Cap the length', 'g = min(g, s · B)', ['B', 's', 'ℓ'], { g: [g, 'norm that the weights may have; before training it starts at ‖v‖_1'] }, `s · B = ${N3(S * B)} → g = ${N3(g)}`);
    s('Rebuild and quantize, rounding towards zero', 'w = g · @{v}{ℓ},   q = trunc(@{w}{s})', ['g', 'v', 's', 'ℓ'], { w: [w, 'normalised weights', { d: 4 }], q: [q, 'integer weights. Truncation can never increase the norm', 'int8'] }, `Σ|q| = ${sum(q.map(Math.abs))}`, { q: (i, j) => `trunc(@{${N4(w[j])}}{${S}}) = ${n(q[j], 0)}` });
    s('Check the worst case', 'a_{max} = Σ|q_i| · (2^{N} − 1),   limit = 2^{P−1} − 1', ['q', 'N'], { 'a_{max}': [wc, 'a bound on what any input can add up to', 'int32'], limit: [lim, 'largest value the accumulator can hold', 'int32'] }, `${n(wc, 0)} ≤ ${n(lim, 0)}: ${wc <= lim ? 'safe for every input' : 'not safe'}`);
  },
  note: 'Many weights become zero when the accumulator is small, so the bound also produces sparsity.'
});

add('bnn', {
  t: 'Binary networks: a dot product with XNOR and a bit count',
  task: 'Weights and activations keep only their sign. A dot product of ±1 values equals twice the number of matching signs minus the length, and matching signs are what XNOR finds.',
  given: () => ({ w: [[0.4, -0.7, 0.2, -0.1, 0.9, -0.3, 0.5, -0.6], 'Float weights of one filter.', { d: 1 }], x: [[1.2, -0.4, -0.9, 0.3, 0.8, -1.1, 0.2, 0.6], 'Input activations.', { d: 1 }] }),
  run({ w, x }, c, s) {
    const bw = w.map(v => v >= 0 ? 1 : 0), bx = x.map(v => v >= 0 ? 1 : 0), a = mean(w.map(Math.abs)), be = mean(x.map(Math.abs)), xn = bw.map((v, i) => v === bx[i] ? 1 : 0), pc = sum(xn), N = w.length, d = 2 * pc - N;
    s('Keep the signs', 'b_w = [w ≥ 0],   b_x = [x ≥ 0]', ['w', 'x'], { 'b_w': [bw, 'weights in one bit each: 1 means +1, 0 means −1', 'bit'], 'b_x': [bx, 'activations in one bit each', 'bit'] }, '');
    s('Keep one average size', 'α = mean|w|,   β = mean|x|', ['w', 'x'], { α: [a, 'scale of the filter; the least-squares best for weights of ±α'], β: [be, 'scale of the activations'] }, `α = ${N3(a)},  β = ${N3(be)}`);
    s('XNOR', 'c = XNOR(b_w, b_x)', ['b_w', 'b_x'], { c: [xn, '1 where the signs agree', 'bit'] }, 'One machine instruction handles 64 or more of these at once.', (i, j) => `${bw[j]} XNOR ${bx[j]} = ${xn[j]}`);
    s('Count the ones', 'k = popcount(c),   d = 2k − N', ['c'], { k: [pc, 'number of agreeing signs', 'int32'], d: [d, 'dot product of the two ±1 vectors', 'int32'] }, `2 · ${pc} − ${N} = ${n(d, 0)}`);
    s('Restore the scale', 'ŷ = α · β · d', ['α', 'β', 'd'], { 'ŷ': [a * be * d, 'approximate dot product'] }, `${N3(a * be * d)}, against a float dot product of ${N3(dot(w, x))}`);
    s('For training: a gradient for sign()', 'm = @{∂b}{∂w} ≈ [|w| ≤ 1]', ['w'], { m: [w.map(v => Math.abs(v) <= 1 ? 1 : 0), 'where the straight-through gradient is passed', 'bool'] }, 'The slope of sign() is 0 almost everywhere, so a stand-in is needed. Later methods use smoother ones.');
  }
});

add('bitnet', {
  t: 'BitNet b1.58: weights of −1, 0 and +1',
  task: 'Every weight becomes one of three values, chosen with the mean magnitude as the unit. Activations are 8-bit. The matrix product then needs additions and subtractions only.',
  given: () => ({ W: [[[0.42, -0.08, 0.91], [-0.33, 0.6, 0.05], [0.12, -0.77, -0.51]], 'Float weights, kept during training.', { d: 2 }], x: [[1.4, -0.6, 0.25], 'Activations of one token.', { d: 2 }] }),
  run({ W, x }, c, s) {
    const g = mean(map(W, Math.abs)), t = map(W, w => clip(rne(w / g), -1, 1)), a = amax(x), qx = x.map(v => clip(rne(v * 127 / a), -127, 127)), acc = t.map(r => dot(r, qx)), y = acc.map(v => v * g * a / 127), f5 = flat(t).slice(0, 5).map(k => k + 1);
    s('Mean magnitude as the unit', 'γ = mean|W|', ['W'], { γ: [g, 'one scale for the matrix', { d: 4 }] }, `γ = ${N4(g)}`);
    s('Round to three values', 'W̃ = clip(round(@{W}{γ}), −1, 1)', ['W', 'γ'], { 'W̃': [t, 'ternary weights; log_2 3 = 1.58 bits each', 'ternary'] }, `${flat(t).filter(v => v === 0).length} of 9 are zero`, (i, j) => `clip(round(${N3(W[i][j] / g)}), −1, 1) = ${n(t[i][j], 0)}`);
    s('Quantize the activations to 8 bits', 'q_x = round(x · @{127}{max|x|})', ['x'], { 'q_x': [qx, 'integer activations, with their own scale for each token', 'int8'] }, `127 / ${N2(a)} = ${N2(127 / a)}`, (i, j) => `round(${N2(x[j])} · ${N2(127 / a)}) = ${n(qx[j], 0)}`);
    s('Multiply without multiplying', 'a_i = Σ_{j: W̃=+1} q_{x,j} − Σ_{j: W̃=−1} q_{x,j}', ['W̃', 'q_x'], { a: [acc, 'accumulators', 'int32'] }, '', (i, j) => `${t[j].map((v, k) => v ? (v > 0 ? '+ ' : '− ') + '(' + n(qx[k], 0) + ')' : '').filter(Boolean).join(' ') || '0'} = ${n(acc[j], 0)}`);
    s('Scale back', 'y = γ · @{max|x|}{127} · a,   y_{float} = W x', ['a', 'γ', 'x'], { y: [y, 'layer output'], 'y_{float}': [W.map(r => dot(r, x)), 'what the float weights would give'] }, 'The two differ, and that is expected: the model is trained with ternary weights from the start and never relies on the float ones.', (i, j) => `${N4(g)} · ${n(a / 127, 5)} · ${n(acc[j], 0)} = ${N3(y[j])}`);
    s('Pack for storage', 'B = Σ_k (W̃_k + 1) · 3^{4−k},   3^5 = 243 ≤ 256', ['W̃'], { B: [f5.reduce((v, k) => v * 3 + k, 0), 'five weights in one byte, as a base-3 number', 'uint8'] }, `digits ${f5.join(' ')} in base 3.  8 / 5 = 1.6 bits per weight.`);
  }
});

add('llmqat', {
  t: 'QAT for language models: block by block, then the steps alone',
  task: 'EfficientQAT first trains the weights and quantization parameters of one transformer block at a time to match its float output. Then it freezes the integers and trains only the step sizes through the whole model.',
  ctl: [BITS(3, [4, 3, 2])],
  given: () => ({ W: [[[0.52, -0.21, 0.33], [-0.47, 0.88, 0.14]], 'Weights of a block that is a single linear layer here.', { d: 2 }], X: [[[0.8, -0.3, 1.1], [0.2, 0.9, -0.5]], 'Inputs from the training text.', { d: 1 }] }),
  run({ W, X }, c, s) {
    const m = qm(c.b), Y = mul(X, T(W)), S = W.map(r => amax(r) / m), Qi = V => V.map((r, i) => r.map(v => clip(rne(v / S[i]), -m, m))), Q = V => Qi(V).map((r, i) => r.map(v => v * S[i])), L = D => mse(mul(X, T(D)), Y), D0 = Q(W), gr = V => map(mul(T(sub(mul(X, T(Q(V))), Y)), X), g => g / 2), G0 = gr(W); let V = W, best = { L: L(D0), V: W };
    for (let t = 0; t < 200; t++) { V = zip(V, gr(V), (v, g) => v - 0.05 * g); const l = L(Q(V)); if (l < best.L - 1e-12) best = { L: l, V }; }
    const q = Qi(best.V), S2 = q.map((r, i) => { const z = X.map(x => dot(r, x)), d = dot(z, z); return d ? dot(z, T(Y)[i]) / d : S[i]; }), L2 = L(q.map((r, i) => r.map(v => v * S2[i])));
    s('Record the float output of the block', 'Y = X W^T', ['X', 'W'], { Y: [Y, 'target of phase 1'] }, '');
    s('Start with plain quantization', 's_i = @{max|W_i|}{q_{max}},   Ŵ_i = s_i · round(@{W_i}{s_i})', ['W'], { s: [S, 'one step size for each output row', { d: 4 }], 'Ŵ': [D0, 'quantized weights'] }, `block error ${N5(L(D0))}`);
    s('Compute the gradient of the block error', 'G = @{∂L}{∂Ŵ},   L = mean((X Ŵ^T − Y)^2)', ['X', 'Ŵ', 'Y'], { G: [G0, 'straight-through gradient at the start', { d: 4 }] }, 'Only this block has to be in GPU memory.');
    s('Phase 1: train the block', 'W ← W − η · G,   repeated', ['W', 'G'], { W: [best.V] }, `best block error in 200 steps: ${N5(best.L)}. The step sizes are trained as well in the real method.`);
    s('Freeze the integers', 'q = clip(round(@{W}{s}))', ['W', 's'], { q: [q, 'final integers; they never change again', I(c.b)] }, '', (i, j) => `round(@{${N3(best.V[i][j])}}{${N4(S[i])}}) = ${n(q[i][j], 0)}`);
    s('Phase 2: train only the step sizes', 's_i ← argmin_s ‖s · X q_i − y_i‖^2', ['q', 'X', 'Y'], { s: [S2] }, 'Here the best step has a closed form. In the real method the loss of the whole model trains all steps together.', (i, j) => `@{⟨X q, y⟩}{⟨X q, X q⟩} = ${N4(S2[j])}`);
    s('Compare', 'mean squared output error', ['q', 's', 'X', 'Y'], { errors: [[L(D0), best.L, L2], 'output error after each stage', { d: 6, c: ['plain', 'phase 1', 'phase 2'] }] }, 'LLM-QAT goes a different way: it distils the float model on text that the model wrote itself, and quantizes the KV cache as well.');
  }
});

add('paretoq', {
  t: 'ParetoQ: one budget, more weights or more bits?',
  task: 'With a fixed number of bytes, a model can have few weights with many bits or many weights with few bits. At 2 bits and below the quantizer itself changes: binary and ternary levels get one shared magnitude.',
  ctl: [{ k: 'B', label: 'Memory for weights', v: 1, o: [[0.5, '0.5 GB'], [1, '1 GB'], [2, '2 GB']] }],
  given: () => ({ w: [[0.42, -0.08, 0.91, -0.33, 0.6, 0.05, 0.12, -0.77], 'A few weights to quantize.', { d: 2 }], β: [[1, 1.585, 2, 3, 4, 8], 'Bit-widths to compare.', { d: 2, fix: 1 }] }),
  run({ w, β: bits }, c, s) {
    const P = bits.map(b => c.B * 8 / b), a = mean(w.map(Math.abs)), g = 2 / 3 * amax(w), b1 = w.map(v => v >= 0 ? a : -a), b15 = w.map(v => g * clip(rne(v / g), -1, 1)), S2 = amax(w) / 1.5 * 0.8, b2 = w.map(v => S2 * (clip(Math.floor(v / S2), -2, 1) + 0.5)), b4 = fq(w, amax(w) / 7, 4);
    s('How many weights fit?', 'P = @{8 · bytes}{β}', ['β'], { P: [P, 'billions of weights within the budget', { d: 2, c: bits.map(b => N2(b) + ' bit') }] }, `budget ${c.B} GB`, (i, j) => `@{8 · ${c.B}}{${N2(bits[j])}} = ${N2(P[j])} billion`);
    s('1 bit: sign and mean magnitude', 'ŵ_1 = α · sign(w),   α = mean|w|', ['w'], { 'ŵ_1': [b1, 'binary weights'] }, `α = ${N3(a)}`);
    s('1.58 bits: add a zero', 'ŵ_{1.58} = α · clip(round(@{w}{α}), −1, 1)', ['w'], { 'ŵ_{1.58}': [b15, 'ternary weights'] }, `α = ${N3(g)}, two thirds of the largest weight in this example; training would learn it`);
    s('2 bits: four levels around zero', 'ŵ_2 = s · (clip(⌊@{w}{s}⌋, −2, 1) + ½)', ['w'], { 'ŵ_2': [b2, 'levels −1.5s, −0.5s, 0.5s, 1.5s'] }, `s = ${N3(S2)}. The integers −2, −1, 0, 1 would reach further on one side, and with four levels that matters.`);
    s('4 bits: a step on integer levels', 'ŵ_4 = s · clip(round(@{w}{s}), −7, 7)', ['w'], { 'ŵ_4': [b4, 'the levels include 0 again'] }, '');
    s('Weigh error against size', 'MSE = mean((ŵ − w)^2)   for each width', ['w', 'ŵ_1', 'ŵ_{1.58}', 'ŵ_2', 'ŵ_4'], { MSE: [[b1, b15, b2, b4].map(q => mse(q, w)), 'error of the same eight weights', { d: 5, c: ['1 bit', '1.58 bit', '2 bit', '4 bit'] }] }, 'Error per weight falls as bits are added, and so does the number of weights. Which effect wins can only be found by training models of each kind.');
  }
});

add('fp8', {
  t: 'Casting to FP8 (E4M3): sign, exponent, mantissa',
  task: 'A floating-point number spends its bits on a power of two and on a position between two powers. FP8 inference scales the tensor so that its largest value fits, then rounds each number to one of 253 values.',
  ctl: [{ k: 'sc', label: 'Scaling', v: 1, o: [[1, 'Scale the maximum to 448'], [0, 'No scaling']] }],
  given: () => ({ x: [[0.73, -12.4, 0.0051, 310, -1.9, 0.0004], 'Values with a wide range, as in the hidden states of a transformer.', { d: 4 }] }),
  run({ x }, c, s) {
    const S = c.sc ? amax(x) / 448 : 1, v = x.map(k => k / S), lg = v.map(k => Math.log2(Math.max(Math.abs(k), 1e-300))), e = lg.map(l => Math.max(Math.floor(l + 1e-12), -6)), u = e.map(k => 2 ** (k - 3)), r = v.map(fp8), xh = r.map(k => k * S);
    s('Scale the tensor', 's = @{max|x|}{448},   v = @{x}{s}', ['x'], { s: [S, 'tensor scale in float32', { d: 5 }], v: [v, 'values to encode', { d: 4 }] }, c.sc ? `448 is the largest E4M3 number.  s = ${N5(S)}` : 's = 1: the values are cast as they are.');
    s('Find the exponent', 'e = max(⌊log_2|v|⌋, −6)', ['v'], { e: [e, 'power of two at or below |v|. −6 is the smallest; numbers below 2^{−6} are subnormal', 'int32'] }, '', (i, j) => `log_2 ${N4(Math.abs(v[j]))} = ${N2(lg[j])} → ${n(e[j], 0)}`);
    s('The gap between neighbours at that exponent', 'u = 2^{e − 3}', ['e'], { u: [u, 'spacing of representable numbers: it grows with the value', { d: 5 }] }, 'Three mantissa bits give 8 steps between two powers of two.', (i, j) => `2^{${n(e[j] - 3, 0)}} = ${N5(u[j])}`);
    s('Round to the nearest neighbour', 'v̂ = sign(v) · min(round(@{|v|}{u}) · u, 448)', ['v', 'u'], { 'v̂': [r, 'the FP8 values', { ty: 'fp8', d: 5 }] }, '', (i, j) => `round(@{${N4(Math.abs(v[j]))}}{${N5(u[j])}}) = ${n(rne(Math.abs(v[j]) / u[j]), 0)},  times ${N5(u[j])}${v[j] < 0 ? ', with the sign' : ''} = ${N5(r[j])}`);
    const bits = r.map(k => { const a = Math.abs(k), sb = k < 0 ? '1' : '0'; if (a < 2 ** -6) return sb + ' 0000 ' + Math.round(a * 512).toString(2).padStart(3, '0'); const E = Math.floor(Math.log2(a) + 1e-12); return sb + ' ' + (E + 7).toString(2).padStart(4, '0') + ' ' + Math.round((a / 2 ** E - 1) * 8).toString(2).padStart(3, '0'); });
    s('Write the bits', 'bits = sign, exponent + 7, mantissa of v̂', ['v̂'], { bits: [bits, 'the stored byte: 1 + 4 + 3 bits', { ty: 'fp8' }] }, 'The exponent is stored with a bias of 7. The field 0000 marks a subnormal number.');
    s('Scale back and compare', 'x̂ = s · v̂,   rel = @{|x̂ − x|}{|x|}', ['v̂', 's', 'x'], { 'x̂': [xh, 'decoded values', { d: 5 }], rel: [xh.map((k, i) => Math.abs(k - x[i]) / Math.abs(x[i])), 'relative error', { d: 4 }] }, 'For normal numbers it stays at or below 1/16. An int8 grid over the same range would have a constant absolute error instead.');
  }
});

add('fp4', {
  t: 'Block-scaled FP4: MXFP4 and NVFP4',
  task: 'FP4 has only 15 values: 0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6. They become useful because each small block of numbers has its own scale. Here blocks of eight stand in for the 16 (NVFP4) or 32 (MXFP4) of the real formats.',
  ctl: [{ k: 'f', label: 'Format', v: 'nv', o: [['nv', 'NVFP4: FP8 block scale'], ['mx', 'MXFP4: power-of-two scale']] }],
  given: () => ({ X: [[[0.21, -0.55, 0.08, 1.31, -0.42, 0.67, -0.03, 0.9], [14.2, -3.3, 0.7, -8.6, 5.1, 2.2, -11.9, 0.4]], 'Two blocks of one tensor. The second holds outliers.', { d: 2, r: ['block 1', 'block 2'] }] }),
  run({ X }, c, s) {
    const a = X.map(amax), nv = c.f === 'nv', raw = a.map(v => v / 6), G = Math.max(...raw) / 448, sc = nv ? raw.map(v => fp8(v / G) * G) : a.map(v => 2 ** (Math.floor(Math.log2(v)) - 2)), V = X.map((r, i) => r.map(v => v / sc[i])), Q = map(V, fp4), D = Q.map((r, i) => r.map(v => v * sc[i])), one = map(X, v => fp4(v / (max(a) / 6)) * max(a) / 6);
    s('Largest magnitude of each block', 'a_b = max|X_b|', ['X'], { a: [a, 'one number for each block', { d: 2 }] }, '');
    if (nv) { s('Ideal block scale', 's_b = @{a_b}{6}', ['a'], { s: [raw, 'maps the block maximum to 6, the largest FP4 value', { d: 5 }] }, ''); s('Store the block scales in FP8', 'G = @{max_b s_b}{448},   s_b ← G · fp8(@{s_b}{G})', ['s'], { G: [G, 'one float32 scale for the tensor', { d: 6 }], s: [sc] }, 'Two levels of scale: one FP8 number for each block, one FP32 number for the tensor.', { s: (i, j) => `G · fp8(${N3(raw[j] / G)}) = ${N5(sc[j])}` }); }
    else s('Power-of-two block scale', 's_b = 2^{⌊log_2 a_b⌋ − 2}', ['a'], { s: [sc, 'stored as an 8-bit exponent. The block maximum lands between 4 and 8, and is clipped above 6', { d: 4 }] }, '', (i, j) => `2^{⌊${N2(Math.log2(a[j]))}⌋ − 2} = ${N4(sc[j])}`);
    s('Divide each block by its scale', 'V = @{X_b}{s_b}', ['X', 's'], { V: [V, 'values on the range of FP4'] }, '', (i, j) => `@{${N2(X[i][j])}}{${N4(sc[i])}} = ${N3(V[i][j])}`);
    s('Round to the nearest FP4 value', 'q = fp4(V)', ['V'], { q: [Q, 'four bits each: 1 sign, 2 exponent, 1 mantissa', { ty: 'fp4', d: 1 }] }, '', (i, j) => `${N3(V[i][j])} → ${N1(Q[i][j])}`);
    s('Decode and compare', 'X̂ = s_b · q', ['q', 's'], { 'X̂': [D, 'decoded values', { d: 2 }] }, `MSE of each block: ${N5(mse(D[0], X[0]))} and ${N4(mse(D[1], X[1]))}`, (i, j) => `${N4(sc[i])} · ${N1(Q[i][j])} = ${N3(D[i][j])},  error ${N3(D[i][j] - X[i][j])}`);
    s('What a single scale would do', 'X_1 = σ · fp4(@{X}{σ}),   σ = max|X| / 6', ['X'], { 'X_1': [one, 'the whole tensor with one scale', { d: 2 }] }, `MSE of block 1: ${N5(mse(one[0], X[0]))}. The outliers of block 2 would decide how block 1 is stored.`);
  }
});

add('lptrain', {
  t: 'Training in FP8: which tensor is rounded where',
  task: 'One training step of a linear layer in 8-bit floating point. Weights, activations and gradients are rounded before every matrix product; the sums and the optimizer stay in higher precision.',
  given: () => ({ W: [[[0.312, -0.147], [0.058, 0.421]], 'Master weights in FP32.', {}], X: [[[0.83, -1.27], [2.4, 0.16]], 'Input activations: 2 samples × 2 features.', { d: 2 }], 'G_y': [[[0.0031, -0.0007], [-0.0124, 0.0046]], 'Gradient arriving from the next layer.', { d: 4 }] }),
  run({ W, X, 'G_y': G }, c, s) {
    const q = A => { const S = amax(A) / 448; return map(A, v => fp8(v / S) * S); }, w = q(W), x = q(X), g = q(G), Y = mul(x, w), GW = mul(T(x), g), GX = mul(g, T(w)), W2 = sub(W, GW);
    s('Round weights and activations to FP8', 'Ŵ = s_W · fp8(@{W}{s_W}),   X̂ = s_X · fp8(@{X}{s_X})', ['W', 'X'], { 'Ŵ': [w, 'weights for this step', { ty: 'fp8', d: 5 }], 'X̂': [x, 'activations for this step', { ty: 'fp8', d: 4 }] }, 'Each scale maps the largest value of its tensor to 448.', { 'Ŵ': (i, j) => `${N3(W[i][j])} → ${N5(w[i][j])}` });
    s('Forward product', 'Y = X̂ Ŵ', ['X̂', 'Ŵ'], { Y: [Y, 'summed in FP32, passed on in BF16', { ty: 'bf16', d: 4 }] }, '', (i, j) => `${x[i].map((v, k) => `(${N4(v)})(${N4(w[k][j])})`).join(' + ')} = ${N4(Y[i][j])}`);
    s('Round the incoming gradient', 'Ĝ_y = s_G · fp8(@{G_y}{s_G})', ['G_y'], { 'Ĝ_y': [g, 'gradients have the widest range, so they gain most from floating point', { ty: 'fp8', d: 6 }] }, `s_G = ${n(amax(G) / 448, 8)}`);
    s('Gradient for the weights', 'G_W = X̂^T Ĝ_y', ['X̂', 'Ĝ_y'], { 'G_W': [GW, 'weight gradient', { d: 5 }] }, `root-mean-square difference from the FP32 gradient: ${n(Math.sqrt(mse(GW, mul(T(X), G))), 6)}`);
    s('Gradient for the layer before', 'G_x = Ĝ_y Ŵ^T', ['Ĝ_y', 'Ŵ'], { 'G_x': [GX, 'continues backwards', { d: 5 }] }, '');
    s('Update the master weights', 'W ← W − η · G_W', ['W', 'G_W'], { W: [W2, null, { d: 4 }] }, 'η = 1 here. Updates are often smaller than one FP8 step, so they must be collected in FP32.', (i, j) => `${N3(W[i][j])} − (${N5(GW[i][j])}) = ${N4(W2[i][j])}`);
    s('Did the rounded weight change?', 'changed = [fp8(W) ≠ Ŵ]', ['W', 'Ŵ'], { changed: [zip(q(W2), w, (a, b) => Math.abs(a - b) > 1e-9 ? 1 : 0), '1 where the FP8 weight is different after the step', 'bool'] }, '');
  }
});

add('pack', {
  t: 'Packing odd widths: 3-bit or 6-bit codes into bytes',
  task: 'Memory is addressed in bytes, but codes can have any width. They are written one after another into a stream of bits, and the stream is cut into bytes.',
  ctl: [{ k: 'b', label: 'Bits for each code', v: 3, data: 1, o: [[3, '3'], [4, '4'], [5, '5'], [6, '6']] }],
  given: c => ({ q: [[5, 1, 7, 2, 0, 6, 3, 4].map(v => v * 2 ** (c.b - 3) + (c.b > 3 ? v % 2 : 0)), 'Eight unsigned codes.', 'uint8'] }),
  run({ q }, c, s) {
    const b = c.b, mk = 2 ** b - 1, by = range(b).map(() => 0); q.forEach((v, i) => { for (let k = 0; k < b; k++) if ((v >> k) & 1) by[Math.floor((i * b + k) / 8)] |= 1 << ((i * b + k) % 8); });
    const at = range(8).map(i => Math.floor(i * b / 8)), of = range(8).map(i => i * b % 8), un = at.map((k, i) => ((by[k] | ((by[k + 1] || 0) << 8)) >> of[i]) & mk), B8 = v => v.toString(2).padStart(8, '0');
    s('Write each code in binary', 'bits = binary(q)', ['q'], { bits: [q.map(v => (v & mk).toString(2).padStart(b, '0')), 'codes, most significant bit first', { ty: 'bit' }] }, `${b} bits for each code`);
    s('Give each code a position', 'p_i = i · b', ['q'], { p: [range(8).map(i => i * b), 'position of its lowest bit in the stream', 'int32'] }, `the stream has ${8 * b} bits`);
    s('Find byte and offset', 'k = ⌊@{p}{8}⌋,   o = p mod 8', ['p'], { k: [at, 'byte in which the code starts', 'int32'], o: [of, 'bit position within that byte; framed codes cross into the next byte', { ty: 'int32', hl: (i, j) => of[j] + b > 8 }] }, `${of.filter(o => o + b > 8).length} of 8 codes cross a byte border and need two reads`);
    s('Shift and combine', 'B[k] |= (q << o) & 255,   and what is left goes to the next byte', ['q', 'k', 'o'], { B: [by, 'packed bytes', 'uint8'] }, `${8 * b} bits = ${b} bytes, against 8 bytes with one code in each`, (i, j) => `byte ${j} = ${B8(by[j])} = ${by[j]}`);
    s('Unpack', "q' = ((B[k] + 256 · B[k + 1]) >> o) & (2^b − 1)", ['B', 'k', 'o'], { "q'": [un, 'codes read back', 'uint8'] }, un.every((v, i) => v === (q[i] & mk)) ? 'Identical to the codes that went in.' : 'Different!', (i, j) => `(${by[at[j]] + 256 * (by[at[j] + 1] || 0)} >> ${of[j]}) & ${mk} = ${un[j]}`);
  }
});

add('bitserial', {
  t: 'Bit-serial arithmetic: one bit-plane at a time',
  task: 'A dot product of any width can be computed with one-bit operations. Each integer is split into its bits; AND and a bit count handle one pair of planes; shifts put the results together.',
  given: () => ({ w: [[3, 0, 2, 1, 3, 2, 1, 0], 'Weights, 2-bit unsigned.', { ty: 'uint2', fix: 1 }], x: [[1, 3, 2, 2, 0, 1, 3, 1], 'Activations, 2-bit unsigned.', { ty: 'uint2', fix: 1 }] }),
  run({ w, x }, c, s) {
    const pl = v => [0, 1].map(k => v.map(a => (a >> k) & 1)), P = pl(w), Q = pl(x), C = P.map(p => Q.map(q => dot(p, q))), y = sum(map(C, (v, i, j) => v * 2 ** (i + j))), rr = ['bit 0', 'bit 1'];
    s('Split into bit-planes', 'P = bits of w,   Q = bits of x', ['w', 'x'], { P: [P, 'planes of the weights, lowest bit first', { ty: 'bit', r: rr }], Q: [Q, 'planes of the activations', { ty: 'bit', r: rr }] }, '', (i, j) => `bit ${i} of ${w[j]} is ${P[i][j]}`);
    s('AND and count, for every pair of planes', 'C_{ij} = popcount(P_i AND Q_j)', ['P', 'Q'], { C: [C, 'number of positions where both bits are 1', { ty: 'int32', r: ['w bit 0', 'w bit 1'], c: ['x bit 0', 'x bit 1'] }] }, '2 bits × 2 bits need 4 passes. The time grows with the product of the widths.', (i, j) => `popcount(${P[i].join('')} AND ${Q[j].join('')}) = ${C[i][j]}`);
    s('Shift and add', 'y = Σ_i Σ_j 2^{i+j} · C_{ij}', ['C'], { y: [y, 'dot product', 'int32'] }, map(C, (v, i, j) => `${2 ** (i + j)} · ${v}`).map(r => r.join(' + ')).join(' + ') + ` = ${y}`);
    s('Check', 'y_{direct} = Σ_k w_k · x_k', ['w', 'x'], { 'y_{direct}': [dot(w, x), 'ordinary dot product', 'int32'] }, 'The same number.');
  }
});

add('matq', {
  t: 'Matryoshka quantization: a 4-bit model inside the 8-bit one',
  task: 'The high bits of an 8-bit code are themselves a 4-bit or 2-bit code. One file can serve several widths, if training makes all of the nested versions good.',
  ctl: [{ k: 'r', label: 'Slice to', v: 4, o: [[2, '2 bits'], [4, '4 bits'], [6, '6 bits']] }],
  given: () => ({ w: [[0.42, -0.08, 0.91, -0.33, 0.6, -0.77], 'Weights.', { d: 2 }] }),
  run({ w }, c, s) {
    const a = amax(w), S = 2 * a / 255, q = w.map(v => clip(rne((v + a) / S), 0, 255)), d = 8 - c.r, h = q.map(v => Math.min((v + 2 ** (d - 1)) >> d, 2 ** c.r - 1)), bin = (v, l) => v.toString(2).padStart(l, '0'), d8 = q.map(v => v * S - a), dr = h.map(v => v * 2 ** d * S - a), ty = U(c.r);
    s('Quantize to 8 bits', 's = @{2 · max|w|}{255},   q_8 = round(@{w + max|w|}{s})', ['w'], { s: [S, 'step of the 8-bit grid', { d: 5 }], 'q_8': [q, 'unsigned 8-bit codes; 0 stands for −max|w|', 'uint8'] }, '', (i, j) => `round(@{${N2(w[j])} + ${N2(a)}}{${N5(S)}}) = ${bin(q[j], 8)} in binary = ${q[j]}`);
    s('Keep the highest bits', 'q_r = min(⌊@{q_8 + 2^{7−r}}{2^{8−r}}⌋, 2^r − 1)', ['q_8'], { 'q_r': [h, 'the short code. Half a step is added first, so that slicing rounds to the nearest', ty] }, `r = ${c.r}: the lowest ${d} bits are dropped`, (i, j) => `${bin(q[j], 8)} → ${bin(h[j], c.r)}  (plain cutting would give ${bin(q[j] >> d, c.r)})`);
    s('Decode both', 'ŵ_8 = s · q_8 − max|w|,   ŵ_r = s · 2^{8−r} · q_r − max|w|', ['q_r', 'q_8', 's', 'w'], { 'ŵ_8': [d8, 'weights from all 8 bits'], 'ŵ_r': [dr, 'weights from the high bits'] }, `MSE ${n(mse(d8, w), 7)} with 8 bits, ${N5(mse(dr, w))} with ${c.r}`, { 'ŵ_r': (i, j) => `${N5(S)} · ${2 ** d} · ${h[j]} − ${N2(a)} = ${N3(dr[j])}` });
    s('Train all widths together', 'L = Σ_r λ_r · L(ŵ_r)', ['ŵ_8', 'ŵ_r'], { errors: [[mse(d8, w), mse(dr, w)], 'here the squared error stands in for the task loss of each width', { d: 7, c: ['8 bit', c.r + ' bit'] }] }, 'Gradients from every width reach the same weights. Only one set of 8-bit codes is stored, and a phone can read the high bits alone.');
  }
});
})();
