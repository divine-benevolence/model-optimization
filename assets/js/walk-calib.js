/* walk-calib.js: ranges, scales and integer execution. Loaded by walk.js; the same file in every guide that uses it. */
(function () {
'use strict';
const WALK = typeof module !== 'undefined' && module.exports ? require('./walk.js') : window.WALK;
const { map, zip, flat, sum, mean, min, max, amax, mse, T, dot, mul, range, clip, rne, n, sg, list, sq, fq } = WALK.h, R = WALK.R18, add = WALK.add;
const I = b => 'int' + b, U = b => 'uint' + b, N2 = x => n(x, 2), N3 = x => n(x, 3), N4 = x => n(x, 4), N5 = x => n(x, 5);
const W0 = [[-0.45, 0.12, 0.03, -0.08], [0.27, 0.56, -0.19, 0.01], [-0.33, 0.08, 0.41, -0.02], [0.15, -0.26, 0.05, 0.22]];
const BITS = (v, l) => ({ k: 'b', label: 'Bits', v, o: (l || [8, 4, 3, 2]).map(x => [x, x + ' bits']) });
const SRC = v => ({ k: 'src', label: 'Tensor', v, data: 1, o: [['toy', 'Small example, −0.45 to 0.56'], ['r18', 'ResNet-18, four real kernels']] });
const KN = ['channel 28', 'channel 29', 'channel 37', 'channel 31'], REAL = 'Four real 3 × 3 kernels of ResNet-18 (layer1.0.conv1), one for each output channel';

add('minmax', {
  t: 'Min–max, per tensor: a conv weight from float32 to int8',
  task: 'Post-training quantization of an image classifier. A weight does not depend on the input, so its smallest and largest values are known at once, and no calibration images are needed. One scale and one zero-point serve the whole tensor.',
  ctl: [BITS(8), { k: 'sch', label: 'Quantizer', v: 'asym', o: [['asym', 'Asymmetric, signed'], ['sym', 'Symmetric, signed']] }, SRC('toy')],
  given: c => ({ W: c.src === 'r18' ? [R.K, REAL + '.', { d: 3, ch: [3, 3], r: KN }] : [W0, 'The weight of a small conv layer: 4 output channels × 4 weights each.', { d: 2 }] }),
  run({ W }, c, s) {
    const lo = min(W), hi = max(W), sym = c.sch === 'sym', A = amax(W), N = flat(W).length;
    s('Read the range from the tensor', 'r_{min} = min(W),   r_{max} = max(W)', ['W'], { 'r_{min}': [lo, 'smallest weight in the tensor'], 'r_{max}': [hi, 'largest weight in the tensor'] }, `r_{min} = ${N3(lo)},  r_{max} = ${N3(hi)}, read from ${N} weights`);
    const qn = sym ? -(2 ** (c.b - 1) - 1) : -(2 ** (c.b - 1)), qx = 2 ** (c.b - 1) - 1;
    s('Fix the integer range', sym ? 'q_{min} = −(2^{b−1} − 1),   q_{max} = 2^{b−1} − 1' : 'q_{min} = −2^{b−1},   q_{max} = 2^{b−1} − 1', [], { 'q_{min}': [qn, 'lowest code: anything below it is clipped to it', 'int32'], 'q_{max}': [qx, 'highest code: anything above it is clipped to it', 'int32'] }, `b = ${c.b}:  q_{min} = ${n(qn, 0)},  q_{max} = ${qx}.  That is ${qx - qn + 1} codes with ${qx - qn} steps between them`);
    const S = sym ? A / qx : (Math.max(hi, 0) - Math.min(lo, 0)) / (qx - qn);
    s('Compute the scale', sym ? 's = @{max(|r_{min}|, |r_{max}|)}{q_{max}}' : 's = @{r_{max} − r_{min}}{q_{max} − q_{min}}', ['r_{min}', 'r_{max}', 'q_{min}', 'q_{max}'], { s: [S, 'the real-valued size of one integer step', { d: 6 }] }, sym ? `s = @{${N3(A)}}{${qx}} = ${n(S, 6)}` : `s = @{${N3(hi)} − (${N3(lo)})}{${qx} − (${n(qn, 0)})} = @{${N3(hi - lo)}}{${qx - qn}} = ${n(S, 6)}`);
    const z = sym ? 0 : clip(rne(qn - Math.min(lo, 0) / S), qn, qx);
    s('Compute the zero-point', sym ? 'z = 0' : 'z = clip(round(q_{min} − @{r_{min}}{s}), q_{min}, q_{max})', sym ? [] : ['r_{min}', 's', 'q_{min}', 'q_{max}'], { z: [z, 'the code that stands for the real number 0', I(c.b)] }, sym ? 'A symmetric grid is centred on 0, so the code 0 already means 0.0.' : `z = round(${n(qn, 0)} − @{${N3(lo)}}{${n(S, 6)}}) = round(${N3(qn - lo / S)}) = ${n(z, 0)}`);
    const V = map(W, x => x / S);
    s('Divide by the scale', 'V = @{W}{s}', ['W', 's'], { V: [V, 'the weights measured in steps, not rounded yet', { d: 2 }] }, 'Still real numbers. The fractional part is what rounding will lose.', (i, j) => `V = @{${N3(W[i][j])}}{${n(S, 6)}} = ${N3(V[i][j])}`);
    const q = map(V, x => clip(rne(x) + z, qn, qx));
    s('Round, shift and clip', 'q = clip(round(V) + z, q_{min}, q_{max})', ['V', 'z', 'q_{min}', 'q_{max}'], { q: [q, 'the integers that are stored in the model file', I(c.b)] }, `Storage: ${N} × 32 bits become ${N} × ${c.b} bits, plus one scale and one zero-point for the tensor.`, (i, j) => `q = clip(round(${N3(V[i][j])}) ${sg(z, 0)}, ${n(qn, 0)}, ${qx}) = ${n(q[i][j], 0)}`);
    const D = map(q, x => S * (x - z));
    s('Dequantize to see what the network will use', 'Ŵ = s · (q − z)', ['q', 's', 'z'], { 'Ŵ': [D, 'the real value each stored code stands for', { d: 4 }] }, 'Integer kernels never build this tensor. It is computed here to measure the loss.', (i, j) => `Ŵ = ${n(S, 6)} · (${n(q[i][j], 0)} − (${n(z, 0)})) = ${N4(D[i][j])}`);
    const E = zip(D, W, (a, b) => a - b), m = mse(D, W), nc = flat(map(V, x => rne(x) + z < qn || rne(x) + z > qx ? 1 : 0)).filter(Boolean).length;
    s('Measure the error', 'E = Ŵ − W,   MSE = mean(E^2)', ['Ŵ', 'W'], { E: [E, 'what quantization changed in each weight. A weight that is only rounded moves by at most s/2', { d: 5 }], MSE: [m, 'mean squared error of the tensor', { d: 8 }] }, `largest |E| = ${N5(amax(E))},  s/2 = ${N5(S / 2)},  clipped weights: ${nc}.  SQNR = 10 · log_{10}(mean(W^2) / MSE) = ${n(10 * Math.log10(mean(map(W, x => x * x)) / m), 1)} dB`, (i, j) => `E = ${N5(D[i][j])} − (${N3(W[i][j])}) = ${N5(E[i][j])}`);
  },
  note: 'Try 4 bits, then switch to the ResNet-18 kernels. The first row has no weight above 0.179 but shares its scale with a row that reaches −1.476, so few codes are left for it. Per-channel scales repair that.'
});

add('ema', {
  t: 'Min–max with a moving average: an activation range from calibration batches',
  task: 'Activations change with every image. Their range is estimated from a few calibration batches, frozen, and then used on images the calibrator never saw. Here a ReLU output is quantized to unsigned integers.',
  ctl: [BITS(8, [8, 4]), { k: 'm', label: 'Momentum β', v: 0.9, o: [[0, '0 (last batch only)'], [0.5, '0.5'], [0.9, '0.9']] }],
  given: () => ({ X: [[[0.0, 1.1, 2.4, 0.6, 3.1], [0.2, 0.0, 1.9, 2.8, 0.9], [0.0, 4.6, 0.7, 1.3, 2.2], [1.2, 0.4, 0.0, 2.9, 3.3]], 'Four calibration batches, one per row, five activations each.', { d: 1, r: ['batch 1', 'batch 2', 'batch 3', 'batch 4'] }], x: [[0.35, 2.75, 0, 3.9, 1.48], 'Activations of a new image, after calibration has ended.', { d: 2 }] }),
  run({ X, x }, c, s) {
    const mx = X.map(r => Math.max(...r)), r = [], qx = 2 ** c.b - 1; mx.forEach((v, t) => r.push(t ? c.m * r[t - 1] + (1 - c.m) * v : v));
    s('Observe each batch', 'M_t = max(X_t)', ['X'], { M: [mx, 'largest activation of each batch. The minimum is 0, because of the ReLU', { d: 2 }] }, '', (i, j) => `M_{${j + 1}} = max(${X[j].map(v => n(v, 1)).join(', ')}) = ${N2(mx[j])}`);
    s('Average over the batches', 'r_1 = M_1,   r_t = β · r_{t−1} + (1 − β) · M_t', ['M'], { r: [r, 'running maximum after each batch; one unusual batch moves it only a little'] }, `β = ${c.m}:  r ends at ${N3(r[3])}, while the largest value seen was ${n(Math.max(...mx), 1)}`, (i, j) => j ? `r_{${j + 1}} = ${c.m} · ${N3(r[j - 1])} + ${n(1 - c.m, 1)} · ${N2(mx[j])} = ${N3(r[j])}` : `r_1 = M_1 = ${N2(mx[0])}`);
    const S = r[3] / qx;
    s('Freeze the range and compute the scale', 's_x = @{r_T}{2^b − 1},   z_x = 0', ['r'], { 's_x': [S, 'activation scale, a constant from now on', { d: 5 }], 'z_x': [0, 'zero-point; 0 because a ReLU output is never negative', U(c.b)] }, `s_x = @{${N3(r[3])}}{${qx}} = ${N5(S)}`);
    const q = x.map(v => clip(rne(v / S), 0, qx)), d = q.map(v => v * S), k = x.map(v => rne(v / S) > qx);
    s('Quantize a new image with the frozen scale', 'q_x = clip(round(@{x}{s_x}), 0, 2^b − 1)', ['x', 's_x'], { 'q_x': [q, 'integer activations that enter the next layer', U(c.b)] }, 'No range is measured here, which is why static quantization adds no work at inference time.', (i, j) => `q = clip(round(@{${N2(x[j])}}{${N5(S)}}), 0, ${qx}) = clip(${n(rne(x[j] / S), 0)}, 0, ${qx}) = ${q[j]}`);
    s('Compare with the original activations', 'x̂ = s_x · q_x,   e = x̂ − x', ['q_x', 's_x', 'x'], { 'x̂': [d, 'what the next layer sees'], e: [d.map((v, i) => v - x[i]), 'error: small from rounding, larger where the value was clipped (framed)', { hl: (i, j) => k[j] }] }, `${k.filter(Boolean).length} of ${x.length} values lie above the frozen range and are clipped`, { 'x̂': (i, j) => `x̂ = ${N5(S)} · ${q[j]} = ${N3(d[j])}`, e: (i, j) => `e = ${N3(d[j])} − ${N2(x[j])} = ${N3(d[j] - x[j])}` });
  }
});

add('granularity', {
  t: 'Per tensor, per channel, per group: how many scales one weight gets',
  task: 'The same four ResNet-18 kernels, quantized symmetrically with one scale for everything, one per output channel, or one per group of three weights. Only the set of weights that share a maximum changes.',
  ctl: [{ k: 'g', label: 'Granularity', v: 'ch', o: [['t', 'Per tensor (1 scale)'], ['ch', 'Per channel (4 scales)'], ['g3', 'Groups of 3 (12 scales)']] }, BITS(4)],
  given: () => ({ W: [R.K, REAL + '.', { r: KN, ch: [3, 3] }] }),
  run({ W }, c, s) {
    const m = 2 ** (c.b - 1) - 1, gw = c.g === 'g3' ? 3 : 9, G = 9 / gw, cl = ['ch 28', 'ch 29', 'ch 37', 'ch 31'];
    const A = W.map(r => range(G).map(g => amax(r.slice(g * gw, g * gw + gw)))), all = max(A), S = c.g === 't' ? all / m : map(A, x => x / m), at = (i, j) => c.g === 't' ? S : S[i][Math.floor(j / gw)];
    s('Take the largest magnitude of each group', 'a_g = max_{w in g} |w|', ['W'], { a: [c.g === 't' ? all : A, c.g === 't' ? 'one value for all 36 weights' : 'one value per group'] }, c.g === 't' ? `a = ${N3(all)}` : `the groups span ${N3(min(A))} to ${N3(all)}, a factor of ${n(all / min(A), 1)}`);
    s('One scale per group', 's_g = @{a_g}{2^{b−1} − 1}', ['a'], { s: [S, 'size of one step inside each group', { d: 5 }] }, `2^{${c.b}−1} − 1 = ${m}`);
    const q = map(W, (x, i, j) => clip(rne(x / at(i, j)), -m, m)), D = map(q, (x, i, j) => x * at(i, j));
    s('Quantize each weight with the scale of its group', 'q = clip(round(@{W}{s_g}), −q_{max}, q_{max})', ['W', 's'], { q: [q, 'stored integers', I(c.b)] }, `distinct codes used in each row: ${q.map(r => new Set(r).size).join(', ')}`, (i, j) => `q = round(@{${N3(W[i][j])}}{${N5(at(i, j))}}) = ${n(q[i][j], 0)}`);
    s('Dequantize', 'Ŵ = s_g · q', ['q', 's'], { 'Ŵ': [D, 'the weights the layer will effectively use'] }, '', (i, j) => `Ŵ = ${N5(at(i, j))} · ${n(q[i][j], 0)} = ${N4(D[i][j])}`);
    const sig = W.map(r => mean(r.map(x => x * x))), e = W.map((r, i) => mse(r, D[i])), db = e.map((x, i) => 10 * Math.log10(sig[i] / Math.max(x, 1e-12)));
    s('Compare the channels', 'SQNR_c = 10 · log_{10} @{mean(W_c^2)}{mean((Ŵ_c − W_c)^2)}', ['W', 'Ŵ'], { SQNR: [db, 'signal to noise of each output channel, in dB; 6 dB is about one bit', { d: 1, c: cl }] }, `worst channel: ${n(Math.min(...db), 1)} dB, with ${c.g === 't' ? 1 : 4 * G} scale${c.g === 't' ? '' : 's'} to store`, (i, j) => `10 · log_{10}(${N5(sig[j])} / ${n(e[j], 7)}) = ${n(db[j], 1)} dB`);
  },
  note: 'With one scale for the tensor, the channel that needs the finest steps pays for the channel with the largest weight.'
});

add('pct', {
  t: 'Percentile clipping: give up the tail to resolve the bulk',
  task: 'Twenty activations of one feature map, sorted by size. One is far from the others. Min–max spends most codes on the empty gap; a percentile cuts the tail.',
  ctl: [{ k: 'p', label: 'Percentile', v: 95, o: [[100, '100 % (min–max)'], [95, '95 %'], [90, '90 %'], [75, '75 %']] }, BITS(4, [8, 4, 3])],
  given: () => ({ X: [[[0.05, 0.11, 0.18, 0.22, 0.31], [0.34, 0.42, 0.47, 0.55, 0.61], [0.68, 0.74, 0.83, 0.9, 1.02], [1.1, 1.24, 1.37, 1.6, 6.2]], 'Calibration activations after a ReLU, already sorted.', { d: 2 }] }),
  run({ X }, c, s) {
    const f = flat(X).slice().sort((a, b) => a - b), N = f.length, pos = (N - 1) * c.p / 100, k = Math.floor(pos), t = k + 1 < N ? f[k] + (pos - k) * (f[k + 1] - f[k]) : f[N - 1], qx = 2 ** c.b - 1, S = t / qx;
    s('Find the rank of the percentile', 'k = (N − 1) · @{p}{100}', ['X'], { k: [pos, 'position in the sorted list, counted from 0', { d: 2 }] }, `k = ${N - 1} · ${c.p / 100} = ${N2(pos)}`);
    s('Read the clipping threshold', 't = X_{⌊k⌋} + (k − ⌊k⌋) · (X_{⌊k⌋+1} − X_{⌊k⌋})', ['X', 'k'], { t: [t, 'largest value that keeps its own code'] }, `t = ${N3(t)}, while max(X) = ${N2(f[N - 1])}`);
    s('Compute the scale from the threshold', 's = @{t}{2^b − 1}', ['t'], { s: [S, 'size of one step', { d: 5 }] }, `s = @{${N3(t)}}{${qx}} = ${N5(S)}.  Min–max would give ${N5(f[N - 1] / qx)}`);
    const q = map(X, x => clip(rne(x / S), 0, qx)), D = map(q, x => x * S);
    s('Quantize: values above the threshold share the last code', 'q = clip(round(@{X}{s}), 0, 2^b − 1)', ['X', 's'], { q: [q, 'integer activations; framed cells lie above the threshold', { ty: U(c.b), hl: (i, j) => X[i][j] > t }] }, `${new Set(flat(q)).size} of ${qx + 1} codes are in use`, (i, j) => `q = clip(round(${N2(X[i][j] / S)}), 0, ${qx}) = ${q[i][j]}`);
    const cl = mean(map(X, (x, i, j) => x > t ? (x - D[i][j]) ** 2 : 0)), ro = mean(map(X, (x, i, j) => x > t ? 0 : (x - D[i][j]) ** 2));
    s('Split the error in two', 'X̂ = s · q,   clipping = @{1}{N} Σ_{X > t} (X̂ − X)^2,   rounding = @{1}{N} Σ_{X ≤ t} (X̂ − X)^2', ['X', 'q', 's', 't'], { 'X̂': [D, 'dequantized activations', { d: 2 }], clipping: [cl, 'error made by cutting the tail', { d: 5 }], rounding: [ro, 'error made by the step size', { d: 5 }] }, `clipping ${N5(cl)} + rounding ${N5(ro)} = MSE ${N5(cl + ro)}`, (i, j) => `X̂ = ${N5(S)} · ${q[i][j]} = ${N3(D[i][j])},  error ${N3(D[i][j] - X[i][j])}`);
  },
  note: 'The mean squared error still counts the clipped outlier in full. Whether losing it matters is a question for the task metric.'
});

add('kl', {
  t: 'KL calibration: compare the histogram before and after',
  task: 'TensorRT’s classic entropy calibrator keeps a histogram of the activations, tries every threshold, and keeps the one whose quantized histogram loses the least information. Real tools use 2,048 bins and 128 levels; here 16 bins become 4 levels.',
  ctl: [{ k: 'i', label: 'Threshold to work through', v: 8, o: [4, 6, 8, 10, 12, 16].map(x => [x, 'after ' + x + ' bins']) }],
  given: () => ({ H: [[42, 61, 55, 40, 28, 19, 12, 8, 5, 3, 2, 1, 1, 0, 0, 2], 'Histogram of |x|: how many calibration values fell in each of 16 bins, each 0.5 wide.', { ty: 'count', c: range(16).map(String) }] }),
  run({ H }, c, s) {
    const L = 4, ed = (l, i) => Math.floor(l * i / L), work = i => {
      const P = H.slice(0, i), cut = sum(H.slice(i)); P[i - 1] += cut; const M = [], E = P.map(() => 0);
      for (let l = 0; l < L; l++) { const a = ed(l, i), b = ed(l + 1, i), m = sum(H.slice(a, b)), nz = P.slice(a, b).filter(v => v > 0).length; M.push(m); for (let k = a; k < b; k++) if (P[k] > 0) E[k] = m / nz; }
      const p = P.map(v => v / sum(P)), q = E.map(v => v / (sum(E) || 1)); return { P, cut, M, E, p, q, d: sum(p.map((v, k) => v > 0 ? v * Math.log(v / Math.max(q[k], 1e-9)) : 0)) };
    };
    const w = work(c.i), ty = { ty: 'count' };
    s('Cut the histogram at a candidate threshold', 'P = H_{0…i−1},   then P_{i−1} += Σ_{k ≥ i} H_k', ['H'], { P: [w.P, 'reference distribution: clipped values land in the last bin that is kept', ty] }, `i = ${c.i}:  ${w.cut} values lie beyond the threshold and are added to bin ${c.i - 1}`);
    s('Merge the bins into the quantized levels', 'M_l = Σ_{k in level l} H_k', ['H'], { M: [w.M, 'counts after quantization to 4 levels, without the clipped values', ty] }, `${c.i} bins into ${L} levels`, (i, j) => `bins ${ed(j, c.i)} to ${ed(j + 1, c.i) - 1}: ${H.slice(ed(j, c.i), ed(j + 1, c.i)).join(' + ')} = ${w.M[j]}`);
    s('Spread each level back over its bins', 'Q_k = @{M_l}{number of non-empty bins in l}', ['M', 'P'], { Q: [w.E, 'what the histogram looks like after quantization', { ty: 'float32', d: 2 }] }, 'Empty bins stay empty, so that quantization is not blamed for them.');
    s('Turn both into probabilities', 'p = @{P}{ΣP},   q = @{Q}{ΣQ}', ['P', 'Q'], { p: [w.p, 'reference probabilities'], q: [w.q, 'quantized probabilities'] }, `ΣP = ${sum(w.P)},  ΣQ = ${n(sum(w.E), 0)}`, { p: (i, j) => `p = @{${w.P[j]}}{${sum(w.P)}} = ${N4(w.p[j])}`, q: (i, j) => `q = @{${N2(w.E[j])}}{${n(sum(w.E), 0)}} = ${N4(w.q[j])}` });
    s('Measure the information lost', 'KL = Σ_k p_k · ln @{p_k}{q_k}', ['p', 'q'], { KL: [w.d, 'relative entropy in nats; 0 means nothing was lost', { d: 5 }] }, `KL = ${N5(w.d)}`);
    const cs = range(13).map(k => k + 4), ds = cs.map(i => work(i).d), b = ds.indexOf(Math.min(...ds)), t = cs[b] * 0.5;
    s('Repeat for every threshold and keep the best', 'KL_i = the divergence for every threshold i,   t = argmin_i KL_i · bin width,   s = @{t}{levels − 1}', ['H'], { 'KL_i': [ds, 'divergence for each number of bins kept; the framed one wins', { c: cs.map(String), hl: (i, j) => j === b }], t: [t, 'clipping threshold'], s: [t / (L - 1), 'scale for 4 unsigned levels'] }, `best i = ${cs[b]},  t = ${cs[b]} · 0.5 = ${n(t, 1)},  s = @{${n(t, 1)}}{3} = ${N3(t / 3)}`);
  },
  note: 'A low threshold is punished because the clipped values pile up in the last bin of P but are missing from Q. A high one is punished because each level has to cover bins with very different counts.'
});

add('mse', {
  t: 'MSE grid search: try many clips, keep the best',
  task: 'Instead of the largest weight, search for the clip that gives the smallest squared error. This is a common way to set 4-bit weight scales and the block scales of FP4 formats.',
  ctl: [BITS(4), SRC('r18')],
  given: c => ({ W: c.src === 'r18' ? [R.K, REAL + '. One scale for all of them.', { d: 3, ch: [3, 3], r: KN }] : [W0, 'A small conv weight.', { d: 2 }] }),
  run({ W }, c, s) {
    const m = 2 ** (c.b - 1) - 1, A = amax(W), rs = [1, .95, .9, .85, .8, .75, .7, .65, .6, .55, .5, .45, .4, .3], ss = rs.map(r => r * A / m), er = ss.map(S => mse(fq(W, S, c.b), W)), k = er.indexOf(Math.min(...er)), cl = rs.map(N2), S = ss[k], q = sq(W, S, c.b);
    s('Start from the largest magnitude', 'a = max |W|', ['W'], { a: [A, 'the clip that min–max would use'] }, `a = ${N3(A)}`);
    s('Lay out candidate clips', 't_k = ρ_k · a,   ρ_k in {1, 0.95, … 0.3}', ['a'], { t: [rs.map(r => r * A), 'candidate clipping thresholds, labelled with ρ', { c: cl }] }, `${rs.length} candidates. Libraries use about 100.`);
    s('One scale per candidate', 's_k = @{t_k}{2^{b−1} − 1}', ['t'], { 's_k': [ss, 'candidate scales', { d: 4, c: cl }] }, `2^{${c.b}−1} − 1 = ${m}`);
    s('Quantize with every candidate and measure', 'MSE_k = mean((s_k · clip(round(@{W}{s_k})) − W)^2)', ['W', 's_k'], { 'MSE_k': [er, 'error for each candidate; the framed one is the smallest', { d: 5, c: cl, hl: (i, j) => j === k }] }, `ρ = 1 gives ${N5(er[0])};  the best is ρ = ${cl[k]} with ${N5(er[k])}`, (i, j) => `ρ = ${cl[j]}:  s = ${N4(ss[j])},  MSE = ${N5(er[j])}`);
    s('Quantize with the winner', 's = s_{k*},   q = clip(round(@{W}{s}), −q_{max}, q_{max})', ['W', 's_k', 'MSE_k'], { s: [S, 'the scale that is stored', { d: 5 }], q: [q, 'stored integers; framed cells were clipped', { ty: I(c.b), hl: (i, j) => Math.abs(rne(W[i][j] / S)) > m }] }, `s = ${N5(S)}`, { q: (i, j) => `round(@{${N3(W[i][j])}}{${N5(S)}}) = ${n(rne(W[i][j] / S), 0)}, kept within ±${m}: ${n(q[i][j], 0)}` });
    s('Dequantize', 'Ŵ = s · q', ['q', 's'], { 'Ŵ': [map(q, x => x * S), 'weights in use'] }, `MSE is ${n(100 * (1 - er[k] / er[0]), 1)} % below min–max`, (i, j) => `Ŵ = ${N5(S)} · ${n(q[i][j], 0)} = ${N4(q[i][j] * S)}`);
  }
});

add('aciq', {
  t: 'ACIQ: the best clip from a formula',
  task: 'If the values follow a bell-shaped curve of known form, the best clip can be computed without a search. Here a Laplace distribution is assumed: its width b is measured from the data.',
  ctl: [{ k: 'b', label: 'Bits M', v: 4, o: [2, 3, 4, 8].map(x => [x, x + ' bits']) }],
  given: () => ({ X: [[[0.12, -0.35, 0.51, -0.08, 0.9], [-1.4, 0.22, 0.05, -0.61, 0.33], [0.77, -0.19, 2.6, -0.45, 0.02]], 'Pre-activation values from calibration.', { d: 2 }] }),
  run({ X }, c, s) {
    const mu = mean(X), b = mean(map(X, x => Math.abs(x - mu))), k = 3 * 4 ** c.b; let u = Math.log(k); for (let i = 0; i < 30; i++) u -= (u * Math.exp(u) - k) / (Math.exp(u) * (u + 1));
    s('Centre', 'μ = mean(X)', ['X'], { μ: [mu, 'mean of the calibration values'] }, `μ = ${N3(mu)}`);
    s('Fit the Laplace width', 'b = mean(|X − μ|)', ['X', 'μ'], { b: [b, 'width of the fitted distribution'] }, `b = ${N3(b)}`);
    s('Write the expected error as a function of the clip α', 'MSE(α) = 2b^2 e^{−α/b} + @{α^2}{3 · 4^M}', ['b'], { M: [c.b, 'number of bits', 'int32'] }, 'First term: values beyond α. Second term: rounding inside. One falls with α, the other grows.');
    s('Set the derivative to zero', 'κ = 3 · 4^{M},   u = @{α}{b}  such that  u · e^{u} = κ', ['M'], { κ: [k, 'right-hand side, which depends only on the bit-width', { d: 0 }], u: [u, 'the solution α/b, found by Newton’s method'] }, `3 · 4^{${c.b}} = ${n(k, 0)},  so α/b = ${N3(u)}`);
    const a = u * b, qx = 2 ** (c.b - 1) - 1, S = a / qx, q = map(X, x => clip(rne((x - mu) / S), -qx, qx)), D = map(q, x => x * S + mu);
    s('Scale the solution to this tensor', 'α* = u · b,   s = @{α*}{2^{M−1} − 1}', ['u', 'b'], { 'α*': [a, 'clip that minimises the expected error'], s: [S, 'step size', { d: 5 }] }, `α* = ${N3(u)} · ${N3(b)} = ${N3(a)}, against a largest |X − μ| of ${N3(amax(map(X, x => x - mu)))}`);
    s('Quantize around the mean', 'q = clip(round(@{X − μ}{s})),   X̂ = s · q + μ', ['X', 'μ', 's'], { q: [q, 'integer codes', I(c.b)], 'X̂': [D, 'values after quantization'] }, `measured MSE = ${N5(mse(D, X))}`, { q: (i, j) => `q = clip(round(@{${N2(X[i][j])} − (${N3(mu)})}{${N4(S)}})) = ${n(q[i][j], 0)}`, 'X̂': (i, j) => `X̂ = ${N4(S)} · (${n(q[i][j], 0)}) + ${N3(mu)} = ${N3(D[i][j])}` });
  }
});

add('oclip', {
  t: 'Outlier decomposition: a dense small part and a sparse exact part',
  task: 'A few very large values would stretch the scale of everything else. As in LLM.int8(), they are taken out, kept in 16 bits, and the rest is quantized with a tight range.',
  ctl: [{ k: 't', label: 'Outlier threshold τ', v: 2, o: [[1, '1.0'], [2, '2.0'], [100, 'none (plain quantization)']] }, BITS(8, [8, 4])],
  given: () => ({ X: [[[0.31, -0.52, 7.4, 0.18], [-0.66, 0.09, -6.1, 0.44], [0.27, 0.71, 5.8, -0.35]], 'Hidden states: 3 tokens × 4 features. Feature 3 is an outlier feature.', { d: 2 }], W: [[[0.4, -0.2], [0.1, 0.5], [0.3, 0.1], [-0.6, 0.2]], 'Weight of the next linear layer.', { d: 1 }] }),
  run({ X, W }, c, s) {
    const col = T(X).map(r => amax(r) > c.t ? 1 : 0), O = map(X, (x, i, j) => col[j] ? x : 0), In = map(X, (x, i, j) => col[j] ? 0 : x), qx = 2 ** (c.b - 1) - 1, S = (amax(In) || 1) / qx, q = map(In, x => rne(x / S));
    s('Mark the outlier columns', 'c_j = [max_i |X_{ij}| > τ]', ['X'], { c: [col, '1 for every feature that contains an outlier', 'bool'] }, `τ = ${c.t === 100 ? '∞' : c.t}:  ${sum(col)} of 4 features marked`, (i, j) => `max |X_{:,${j + 1}}| = ${N2(amax(T(X)[j]))} ${col[j] ? '>' : '≤'} τ → ${col[j]}`);
    s('Split the tensor', 'X = X_{out} + X_{in}', ['X', 'c'], { 'X_{out}': [O, 'outlier columns, kept in 16-bit floating point', { ty: 'fp16', d: 2 }], 'X_{in}': [In, 'everything else', { d: 2 }] }, 'The two parts add up to X.');
    s('Quantize the well-behaved part', 's = @{max|X_{in}|}{2^{b−1} − 1},   q = round(@{X_{in}}{s})', ['X_{in}'], { s: [S, 'step size without the outliers', { d: 5 }], q: [q, 'integer activations', I(c.b)] }, `s = ${N5(S)};  with the outliers it would be ${N5(amax(X) / qx)}`, { q: (i, j) => `q = round(@{${N2(In[i][j])}}{${N5(S)}}) = ${n(q[i][j], 0)}` });
    const Y1 = mul(map(q, x => x * S), W), Y2 = mul(O, W), Y = zip(Y1, Y2, (x, y) => x + y), E = zip(Y, mul(X, W), (x, y) => x - y);
    s('Multiply both parts and add', 'Y = s · (q W) + X_{out} W', ['q', 's', 'X_{out}', 'W'], { Y: [Y, 'layer output'] }, 'The sparse product touches only the outlier columns.', (i, j) => `${N3(Y1[i][j])} ${sg(Y2[i][j], 3)} = ${N3(Y[i][j])}`);
    s('Compare with the exact output', 'E = Y − X W', ['Y', 'X', 'W'], { E: [E, 'output error', { d: 5 }] }, `mean |E| = ${N5(mean(map(E, Math.abs)))}`);
  }
});

add('ocs', {
  t: 'Outlier channel splitting: halve the outlier, use it twice',
  task: 'A channel that holds a very large weight is duplicated and each copy gets half of the value. The function does not change, the range shrinks, and nothing is clipped. The price is a slightly wider layer.',
  ctl: [BITS(4, [4, 3, 8]), { k: 'r', label: 'Splits', v: 1, o: [[0, '0'], [1, '1'], [2, '2']] }],
  given: () => ({ W: [[[0.3, 2.4, -0.2], [-0.5, 0.4, 0.6]], 'Weight: 2 outputs × 3 inputs.', { d: 2 }], x: [[1.2, 0.5, -0.8], 'One input vector.', { d: 2 }] }),
  run({ W, x }, c, s) {
    const y = W.map(r => dot(r, x)), qx = 2 ** (c.b - 1) - 1; let V = W, u = x;
    s('Keep the exact output for later', 'y = W x', ['W', 'x'], { y: [y, 'output before any change'] }, `max|W| = ${N3(amax(W))}`, (i, j) => `${W[j].map((w, k) => `(${N2(w)})(${N2(x[k])})`).join(' + ')} = ${N3(y[j])}`);
    for (let r = 0; r < c.r; r++) {
      const cm = T(V).map(amax), j = cm.indexOf(Math.max(...cm)), V2 = V.map(row => [...row.map((w, k) => k === j ? w / 2 : w), row[j] / 2]), u2 = [...u, u[j]];
      s(`Split ${r + 1}: halve the column with the largest weight and copy it`, 'V = [ … @{V_{:j}}{2} … | @{V_{:j}}{2} ],   u = [ u | u_j ]', r ? ['V', 'u'] : ['W', 'x'], { j: [j + 1, 'column that holds the largest magnitude', 'int32'], V: [V2, 'weight with one more column', { d: 2 }], u: [u2, 'input with that channel repeated', { d: 2 }] }, `column ${j + 1}: maximum ${N3(cm[j])} becomes ${N3(cm[j] / 2)};  range now ${N3(amax(V2))}`); V = V2; u = u2;
    }
    if (!c.r) s('No split', 'V = W,   u = x', ['W', 'x'], { V: [W, 'unchanged weight', { d: 2 }], u: [x, 'unchanged input', { d: 2 }] }, 'Choose 1 or 2 splits to see the difference.');
    const S = amax(V) / qx, q = sq(V, S, c.b), yh = q.map(r => dot(r.map(v => v * S), u)), e0 = fq(W, amax(W) / qx, c.b).map((r, i) => dot(r, x) - y[i]);
    s('Quantize the wider weight', 's = @{max|V|}{2^{b−1} − 1},   q = round(@{V}{s})', ['V'], { s: [S, 'step size', { d: 4 }], q: [q, 'stored integers', I(c.b)] }, `s = ${N4(S)};  without splitting ${N4(amax(W) / qx)}`, { q: (i, j) => `round(@{${N3(V[i][j])}}{${N4(S)}}) = ${n(q[i][j], 0)}` });
    s('Run the layer and compare', 'ŷ = s · q u,   e = ŷ − y', ['q', 's', 'u', 'y'], { 'ŷ': [yh, 'output of the split, quantized layer'], e: [yh.map((v, i) => v - y[i]), 'its error'] }, `error without splitting: ${list(e0)}`);
  }
});

add('intconv', {
  t: 'PTQ end to end: one convolution executed with integers only',
  task: 'The whole path of an int8 convolution in an image classifier: quantize the image patch and the kernel, multiply and add integers, and rescale the result to the int8 grid of the output. Nothing needs floating point once the constants are prepared.',
  ctl: [{ k: 'ry', label: 'Calibrated output range', v: 1.2, o: [[1.2, '0 to 1.2'], [0.3, '0 to 0.3 (too tight)'], [4, '0 to 4 (too wide)']] }],
  given: () => ({ x: [[0.9, 0.2, 0.7, 0.1, 1, 0.4, 0.6, 0.3, 0.8], 'A 3 × 3 patch of the input activation, flattened. Calibrated range 0 to 1.', { d: 2 }], w: [[0.21, -0.45, 0.13, 0.56, 0.38, -0.12, 0.05, 0.3, -0.27], 'One 3 × 3 kernel, flattened.', { d: 2 }], b: [0.1, 'Bias of this output channel.', { d: 2 }] }),
  run({ x, w, b }, c, s) {
    const sx = 1 / 255, sw = amax(w) / 127, sy = c.ry / 255, qx = x.map(v => clip(rne(v / sx), 0, 255)), qw = w.map(v => clip(rne(v / sw), -127, 127)), qb = rne(b / (sx * sw));
    s('Prepare the three scales', 's_x = @{1}{255},   s_w = @{max|w|}{127},   s_y = @{r_y}{255}', ['w'], { 's_x': [sx, 'input scale (uint8, zero-point 0)', { d: 6 }], 's_w': [sw, 'weight scale (int8, symmetric)', { d: 6 }], 's_y': [sy, 'output scale (uint8, zero-point 0), from the calibrated range r_y', { d: 6 }] }, `s_w = @{${N2(amax(w))}}{127} = ${n(sw, 6)},  r_y = ${c.ry}`);
    s('Quantize input and weight', 'q_x = clip(round(@{x}{s_x}), 0, 255),   q_w = clip(round(@{w}{s_w}), −127, 127)', ['x', 'w', 's_x', 's_w'], { 'q_x': [qx, 'input codes', 'uint8'], 'q_w': [qw, 'weight codes', 'int8'] }, '', { 'q_x': (i, j) => `round(@{${N2(x[j])}}{${n(sx, 6)}}) = ${qx[j]}`, 'q_w': (i, j) => `round(@{${N2(w[j])}}{${n(sw, 6)}}) = ${n(qw[j], 0)}` });
    s('Quantize the bias with the product scale', 'q_b = round(@{b}{s_x · s_w})', ['b', 's_x', 's_w'], { 'q_b': [qb, 'bias on the grid of the products, so that it can be added directly', 'int32'] }, `s_x · s_w = ${n(sx * sw, 8)},  q_b = ${n(qb, 0)}`);
    const p = qx.map((v, i) => v * qw[i]), acc = sum(p) + qb;
    s('Multiply and accumulate', 'p_i = q_{x,i} · q_{w,i},   a = Σ_i p_i + q_b', ['q_x', 'q_w', 'q_b'], { p: [p, 'nine products of 8-bit numbers; each needs 16 bits', 'int32'], a: [acc, 'accumulator', 'int32'] }, `a = ${n(sum(p), 0)} ${sg(qb, 0)} = ${n(acc, 0)}`, (i, j) => `${qx[j]} · ${n(qw[j], 0)} = ${n(p[j], 0)}`);
    const M = sx * sw / sy, k = Math.max(0, -Math.floor(Math.log2(M)) - 1), M0 = Math.round(M * 2 ** (31 + k)), rq = rne(acc * M), qy = clip(rq, 0, 255), y = Math.max(0, dot(x, w) + b);
    s('Turn the rescaling factor into an integer and a shift', 'M = @{s_x · s_w}{s_y} = M_0 · 2^{−31−k},   2^{30} ≤ M_0 < 2^{31}', ['s_x', 's_w', 's_y'], { M: [M, 'real factor from the product grid to the output grid', { d: 8 }], k: [k, 'extra right shift', 'int32'], 'M_0': [M0, 'fixed-point multiplier', 'int32'] }, `M = ${n(M, 8)} = ${M0} · 2^{−${31 + k}}`);
    s('Requantize', 'q_y = clip(round(a · M_0 · 2^{−31−k}), 0, 255)', ['a', 'M_0', 'k'], { 'q_y': [qy, 'output code. Clipping at 0 also does the work of the ReLU', 'uint8'] }, `${n(acc, 0)} · ${n(M, 8)} = ${N3(acc * M)} → ${n(rq, 0)}${rq !== qy ? `, clipped to ${qy}` : ''}`);
    s('Check against floating point', 'ŷ = s_y · q_y,   y = max(0, Σ x_i w_i + b)', ['q_y', 's_y', 'x', 'w', 'b'], { 'ŷ': [qy * sy, 'value of the integer result', { d: 4 }], y: [y, 'float32 result', { d: 4 }] }, `error = ${N5(qy * sy - y)};  one output step is ${N5(sy)}`);
  }
});

add('dynamic', {
  t: 'Dynamic quantization: the scale is measured while the model runs',
  task: 'Weights are quantized ahead of time. The activation scale is computed from each input as it arrives, so there is no calibration set and no stale range, at the price of one pass over the activations.',
  ctl: [{ k: 'in', label: 'Input that arrives', v: 0, data: 1, o: [[0, 'Quiet input'], [1, 'Loud input']] }, { k: 'st', label: 'Compare with a fixed range of', v: 2, o: [[2, '±2'], [8, '±8']] }],
  given: c => ({ x: [c.in ? [5.1, -3.4, 7.7, 0.6] : [0.31, -0.24, 0.08, 0.42], 'Activations of the input that has just arrived.', { d: 2 }], 'q_W': [[[45, -12, 90, 33], [-127, 64, 7, 18]], 'Weight, already int8.', 'int8'], 's_W': [0.01, 'Weight scale, known since export.', { d: 3 }] }),
  run({ x, 'q_W': Q, 's_W': sw }, c, s) {
    const a = amax(x), S = a / 127, q = x.map(v => rne(v / S)), A = Q.map(r => dot(r, q)), y = A.map(v => v * S * sw), yt = Q.map(r => dot(r, x) * sw);
    s('Scan the input', 'a = max |x|', ['x'], { a: [a, 'range of this input only'] }, `a = ${N3(a)}`);
    s('Compute the scale on the fly', 's_x = @{a}{127}', ['a'], { 's_x': [S, 'activation scale, valid for this input', { d: 6 }] }, `s_x = ${n(S, 6)}`);
    s('Quantize the input', 'q_x = round(@{x}{s_x})', ['x', 's_x'], { 'q_x': [q, 'integer activations', 'int8'] }, '', (i, j) => `round(@{${N2(x[j])}}{${n(S, 6)}}) = ${n(q[j], 0)}`);
    s('Integer matrix product', 'A = q_W q_x', ['q_W', 'q_x'], { A: [A, 'accumulators', 'int32'] }, '', (i, j) => `${Q[j].map((w, k) => `(${n(w, 0)})(${n(q[k], 0)})`).join(' + ')} = ${n(A[j], 0)}`);
    s('Return to floating point', 'y = s_W · s_x · A', ['A', 's_W', 's_x'], { y: [y, 'output of the layer in float32'] }, `exact: ${list(yt)}`);
    const st = c.st / 127, ys = Q.map(r => sw * dot(r, x.map(v => clip(rne(v / st), -127, 127) * st)));
    s('What a fixed range would have done', 'y_{fix} = s_W · q_W · Q(x),   with the scale r/127', ['x', 'q_W', 's_W'], { 'y_{fix}': [ys, 'output with a scale chosen in advance'], 'e_{dyn}': [y.map((v, i) => v - yt[i]), 'error of the dynamic scheme', { d: 5 }], 'e_{fix}': [ys.map((v, i) => v - yt[i]), 'error with the fixed range', { d: 5 }] }, `The fixed range covers ±${c.st}; this input reaches ${N3(a)}.`);
  }
});
})();
