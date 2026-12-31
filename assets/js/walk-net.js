/* walk-net.js: compact architectures, dynamic inference, graph optimization and hardware mapping. Loaded by walk.js; the same file in every guide that uses it. */
(function () {
'use strict';
const WALK = typeof module !== 'undefined' && module.exports ? require('./walk.js') : window.WALK;
const { map, zip, flat, sum, mean, max, amax, mse, T, dot, mul, range, clip, rne, n, sg, list, norm, fq, softmax } = WALK.h, R = WALK.R18, add = WALK.add;
const N1 = x => n(x, 1), N2 = x => n(x, 2), N3 = x => n(x, 3), N4 = x => n(x, 4), N0 = x => n(x, 0), sub = (A, B) => zip(A, B, (x, y) => x - y), plus = (A, B) => zip(A, B, (x, y) => x + y), had = (A, B) => zip(A, B, (x, y) => x * y);
const conv = (X, K) => range(X.length - K.length + 1).map(i => range(X[0].length - K[0].length + 1).map(j => sum(K.map((r, a) => sum(r.map((k, b) => k * X[i + a][j + b])))))), pad = X => [X[0].map(() => 0), ...X, X[0].map(() => 0)].map(r => [0, ...r, 0]), relu = A => map(A, v => Math.max(0, v));
const IMG = [[1, 2, 0, 1], [0, 1, 3, 1], [2, 1, 0, 2], [1, 0, 1, 1]], K3 = i => range(3).map(r => R.K[i].slice(3 * r, 3 * r + 3)), at1 = v => [[0, 0, 0], [0, v, 0], [0, 0, 0]];

add('bnfold', {
  t: 'BatchNorm folding: the normalisation disappears into the weights',
  task: 'At inference the mean and variance of BatchNorm are constants. A convolution followed by a BatchNorm is then one linear function, and it can be written as a single convolution with new weights. The kernels are real ResNet-18 weights.',
  given: () => ({ W: [[R.K[0], R.K[2]], 'Two 3 × 3 kernels, one for each output channel.', { ch: [3, 3], r: ['channel 28', 'channel 37'] }], μ: [[0.42, -0.15], 'Running mean.', { d: 2 }], v: [[0.25, 1.44], 'Running variance.', { d: 2 }], γ: [[1.2, 0.8], 'Trained scale.', { d: 1 }], β: [[0.1, -0.3], 'Trained shift.', { d: 1 }], x: [[0.5, 1.0, 0.2, 0.8, 1.5, 0.3, 0.1, 0.9, 0.4], 'One 3 × 3 input patch, flattened.', { d: 1 }] }),
  run({ W, μ, v, γ, β, x }, c, s) {
    const g = γ.map((k, i) => k / Math.sqrt(v[i])), y = W.map(w => dot(w, x)), z = y.map((k, i) => g[i] * (k - μ[i]) + β[i]), Wf = W.map((w, i) => w.map(k => k * g[i])), b = β.map((k, i) => k - g[i] * μ[i]);
    s('The original two operations', 'y = W x,   z = γ · @{y − μ}{√v} + β', ['W', 'x', 'μ', 'v', 'γ', 'β'], { y: [y, 'output of the convolution'], z: [z, 'output of the BatchNorm'] }, '', (i, j) => `Σ w·x = ${N3(y[j])}`);
    s('Collect the constant factor', 'g = @{γ}{√v}', ['γ', 'v'], { g: [g, 'one factor for each channel'] }, '', (i, j) => `@{${N1(γ[j])}}{√${N2(v[j])}} = ${N3(g[j])}`);
    s('Fold it into the weight', 'W_f = g · W', ['g', 'W'], { 'W_f': [Wf, 'new kernels'] }, '', (i, j) => `${N3(g[i])} · ${N3(W[i][j])} = ${N3(Wf[i][j])}`);
    s('Fold the rest into the bias', 'b_f = β − g · μ', ['β', 'g', 'μ'], { 'b_f': [b, 'new bias'] }, '', (i, j) => `${N1(β[j])} − ${N3(g[j])} · (${N2(μ[j])}) = ${N3(b[j])}`);
    s('One operation instead of two', 'z_f = W_f x + b_f', ['W_f', 'x', 'b_f'], { 'z_f': [Wf.map((w, i) => dot(w, x) + b[i]), 'the same numbers as z'] }, `z was ${list(z)}`);
    s('What this does to quantization', 'r_i = max|W_{f,i}|', ['W_f'], { r: [Wf.map(amax), 'range of each kernel after folding; before it was ' + W.map(w => N3(amax(w))).join(' and ')] }, 'Channels with a small variance get large weights. So fold first and quantize afterwards, with one scale for each channel.');
  }
});

add('repvgg', {
  t: 'RepVGG: train three branches, ship one',
  task: 'During training a block has a 3 × 3 convolution, a 1 × 1 convolution and a skip connection. All three are linear, so at the end they add up to one 3 × 3 kernel. The 3 × 3 kernel here is a real ResNet-18 weight.',
  given: () => ({ X: [IMG, 'Input feature map.', { d: 0 }], 'K_3': [K3(2), '3 × 3 branch.', {}], k: [0.35, '1 × 1 branch: one weight.', { d: 2 }], g: [[1.1, 0.8, 0.9], 'BatchNorm factors γ/σ of the three branches (their biases are left out).', { d: 1, c: ['3 × 3', '1 × 1', 'skip'] }] }),
  run({ X, 'K_3': K, k, g }, c, s) {
    const P = pad(X), a = map(conv(P, K), v => v * g[0]), b = map(X, v => v * k * g[1]), d = map(X, v => v * g[2]), Y = plus(plus(a, b), d), F = map(K, v => v * g[0]), F1 = at1(k * g[1]), F2 = at1(g[2]), S = plus(plus(F, F1), F2);
    s('Training: run three branches and add', 'Y = g_1 · (K_3 * X) + g_2 · (k * X) + g_3 · X', ['X', 'K_3', 'k', 'g'], { Y: [Y, 'output of the block'] }, 'The star is a convolution with a border of zeros.', (i, j) => `${N3(a[i][j])} ${sg(b[i][j], 3)} ${sg(d[i][j], 3)} = ${N3(Y[i][j])}`);
    s('Fold the BatchNorm of the 3 × 3 branch', 'A = g_1 · K_3', ['g', 'K_3'], { A: [F, 'first part'] }, '');
    s('Write the 1 × 1 branch as a 3 × 3 kernel', 'B = pad(g_2 · k)', ['g', 'k'], { B: [F1, 'second part: one value in the centre'] }, `${N1(g[1])} · ${N2(k)} = ${N3(g[1] * k)}`);
    s('Write the skip connection as a kernel', 'I = pad(g_3)', ['g'], { I: [F2, 'third part: the identity copies the centre'] }, 'With several channels, only the kernel from a channel to itself gets this 1.');
    s('Add the kernels', 'K = A + B + I', ['A', 'B', 'I'], { K: [S, 'the kernel that is deployed'] }, '', (i, j) => `${N3(F[i][j])} + ${N3(F1[i][j])} + ${N3(F2[i][j])} = ${N3(S[i][j])}`);
    s('Deployment: one convolution', "Y' = K * X", ['K', 'X'], { "Y'": [conv(P, S), 'output of the single convolution'] }, `largest difference from Y: ${n(amax(sub(conv(P, S), Y)), 12)}`);
  }
});

add('qarep', {
  t: 'QARepVGG: why the merged kernel is hard to quantize',
  task: 'Merging puts a large number into the centre of the kernel, and the BatchNorm factors of the branches can be large too. One scale then has to cover both the centre and the small outer weights. QARepVGG changes the block so that this does not happen.',
  ctl: [{ k: 'b', label: 'Bits', v: 8, o: [[8, '8 bits'], [6, '6 bits'], [4, '4 bits']] }],
  given: () => ({ A: [K3(0), 'The 3 × 3 part, already folded (a real kernel).', {}], 'g_1': [6.5, 'BatchNorm factor of the 1 × 1 branch. A channel with little variance makes it large.', { d: 1 }], k: [0.3, 'Weight of the 1 × 1 branch.', { d: 1 }], 'g_I': [4.0, 'BatchNorm factor of the skip branch.', { d: 1 }] }),
  run({ A, 'g_1': g1, k, 'g_I': gI }, c, s) {
    const m = 2 ** (c.b - 1) - 1, Kv = plus(A, at1(g1 * k + gI)), Kq = plus(A, at1(k + 1)), S = K => amax(K) / m, out = K => { const D = fq(K, S(K), c.b); let e = 0, t = 0; K.forEach((r, i) => r.forEach((v, j) => { if (i !== 1 || j !== 1) { e += (D[i][j] - v) ** 2; t += v * v; } })); return e / t; };
    s('RepVGG: merge with the BatchNorm factors', 'K = A + pad(g_1 · k + g_I)', ['A', 'g_1', 'k', 'g_I'], { K: [Kv, 'merged kernel'] }, `centre: ${N3(A[1][1])} + ${N3(g1 * k)} + ${N1(gI)} = ${N3(Kv[1][1])}`);
    s('Its scale', 's = @{max|K|}{2^{b−1} − 1}', ['K'], { s: [S(Kv), 'step size, set by the centre', { d: 5 }] }, `the outer weights are at most ${N3(Math.max(...flat(A)))}, only ${N1(Math.max(...flat(A)) / S(Kv))} steps`);
    s('Quantize', 'K̂ = s · round(@{K}{s})', ['K', 's'], { 'K̂': [fq(Kv, S(Kv), c.b), 'quantized kernel'] }, `relative error of the eight outer weights: ${n(100 * out(Kv), 3)} %`);
    s('QARepVGG: no BatchNorm on the small branches', "K' = A + pad(k + 1)", ['A', 'k'], { "K'": [Kq, 'merged kernel with a moderate centre'] }, 'One BatchNorm after the sum keeps the training stable.');
    s('Quantize again', "s' = @{max|K'|}{2^{b−1} − 1},   K̂' = s' · round(@{K'}{s'})", ["K'"], { "s'": [S(Kq), 'smaller step', { d: 5 }], "K̂'": [fq(Kq, S(Kq), c.b), 'quantized kernel'] }, `relative error of the outer weights: ${n(100 * out(Kq), 3)} %`);
  }
});

add('dbb', {
  t: 'Diverse Branch Block: more kinds of branches that still merge',
  task: 'Not only parallel branches can be merged. A 1 × 1 convolution followed by a 3 × 3 convolution is a single 3 × 3 convolution, and average pooling is a convolution with equal weights.',
  given: () => ({ p: [[0.6, -0.4], '1 × 1 convolution from 2 input channels to 1.', { d: 1 }], K: [K3(1), '3 × 3 convolution after it (a real kernel).', {}], X: [[[1, 0.5, 0.2, 0.8, 1.2, 0.4, 0.1, 0.9, 0.3], [0.4, 1.0, 0.6, 0.2, 0.7, 1.1, 0.5, 0.3, 0.8]], 'Input patch: 2 channels × 3 × 3.', { d: 1, ch: [3, 3] }] }),
  run({ p, K, X }, c, s) {
    const f = flat(K), h = X[0].map((_, i) => p[0] * X[0][i] + p[1] * X[1][i]), y1 = dot(h, f), M = p.map(v => f.map(k => v * k)), av = range(2).map(i => f.map(() => i === 0 ? 1 / 9 : 0)), S = plus(M, av), y2 = mean(X[0]);
    s('Training: 1 × 1, then 3 × 3', 'h = p_1 X_1 + p_2 X_2,   y_1 = Σ K ⊙ h', ['p', 'X', 'K'], { h: [range(3).map(i => h.slice(3 * i, 3 * i + 3)), 'mixed channel'], 'y_1': [y1, 'output of the first branch', { d: 4 }] }, '');
    s('Merge the sequence', 'M_c = p_c · K', ['p', 'K'], { M: [M, 'one 3 × 3 kernel for each input channel', { ch: [3, 3], d: 4 }] }, 'The 1 × 1 weights only mix kernels.', (i, j) => `${N1(p[i])} · ${N3(f[j])} = ${N4(M[i][j])}`);
    s('Average pooling as a kernel', 'P = 1/9 at every position,   from channel 1 to itself', [], { P: [av, 'pooling branch', { ch: [3, 3] }] }, '');
    s('Add the parallel branches', 'F = M + P', ['M', 'P'], { F: [S, 'the deployed kernel', { ch: [3, 3], d: 4 }] }, '');
    s('Check', 'y = Σ_c Σ F_c ⊙ X_c', ['F', 'X'], { y: [sum(had(S, X)), 'output of the merged layer', { d: 4 }] }, `branches: ${N4(y1)} + ${N4(y2)} = ${N4(y1 + y2)}`);
  }
});

add('orepa', {
  t: 'OREPA: merge the kernels before the convolution, during training',
  task: 'RepVGG and DBB run every branch on the feature map in every training step. OREPA replaces the BatchNorm in the branches by plain scales. The kernels can then be merged first, and only one convolution is needed, also in training.',
  given: () => ({ 'K_1': [K3(1), 'Kernel of branch 1.', {}], 'K_2': [K3(0), 'Kernel of branch 2.', {}], a: [[0.9, 0.5], 'Trainable scale of each branch. Linear scaling takes the place of BatchNorm.', { d: 1 }], X: [range(3).map(i => IMG[i].slice(0, 3)), 'Input patch.', { d: 0 }], t: [0.5, 'Wanted output.', { d: 1 }] }),
  run({ 'K_1': A, 'K_2': B, a, X, t }, c, s) {
    const K = zip(A, B, (x, y) => a[0] * x + a[1] * y), y = sum(had(K, X)), e = y - t, G = map(X, v => e * v), ga = [sum(had(G, A)), sum(had(G, B))];
    s('Merge first', 'K = a_1 · K_1 + a_2 · K_2', ['a', 'K_1', 'K_2'], { K: [K, 'one kernel, built anew in every step'] }, '', (i, j) => `${N1(a[0])} · ${N3(A[i][j])} ${sg(a[1], 1)} · ${N3(B[i][j])} = ${N3(K[i][j])}`);
    s('One convolution, then one BatchNorm', 'y = Σ K ⊙ X', ['K', 'X'], { y: [y, 'output'] }, 'On a real feature map, this is where the time and memory of the other branches is saved.');
    s('Gradient of the merged kernel', 'G = (y − t) · X', ['y', 't', 'X'], { G: [G, 'one gradient for the merged kernel'] }, `y − t = ${N3(e)}`);
    s('Hand it to the branches', 'g_b = Σ G ⊙ K_b,   G_b = a_b · G', ['G', 'K_1', 'K_2', 'a'], { g: [ga, 'gradient of the two scales'], 'G_1': [map(G, v => v * a[0]), 'gradient of kernel 1'], 'G_2': [map(G, v => v * a[1]), 'gradient of kernel 2'] }, 'The scales give each branch its own learning speed, which is what the extra branches are for.');
    s('Update', 'a ← a − η · g', ['a', 'g'], { a: [a.map((v, i) => v - 0.02 * ga[i]), null, { d: 4 }] }, 'η = 0.02');
  }
});

add('dwsep', {
  t: 'Depthwise-separable convolution: filter first, mix afterwards',
  task: 'An ordinary convolution filters and mixes channels at once. A depthwise convolution filters each channel on its own, and a 1 × 1 convolution mixes them. That takes far fewer multiplications.',
  given: () => ({ X: [[flat(IMG), [0, 1, 1, 2, 1, 0, 2, 1, 1, 1, 0, 0, 2, 0, 1, 1]], 'Input: 2 channels × 4 × 4.', { d: 0, ch: [4, 4] }], D: [[R.K[2], R.K[3]], 'Depthwise kernels: one 3 × 3 kernel for each channel (real weights).', { ch: [3, 3] }], P: [[[0.5, -1.0], [1.0, 0.3], [-0.2, 0.8]], 'Pointwise weights: 3 outputs × 2 channels.', { d: 1 }] }),
  run({ X, D, P }, c, s) {
    const im = r => range(4).map(i => r.slice(4 * i, 4 * i + 4)), k = r => range(3).map(i => r.slice(3 * i, 3 * i + 3)), H = X.map((x, i) => flat(conv(im(x), k(D[i])))), Y = mul(P, H), C = [32, 64, 128, 256];
    s('Depthwise: each channel gets its own filter', 'H_c = D_c * X_c', ['X', 'D'], { H: [H, 'filtered channels, 2 × 2 each', { ch: [2, 2] }] }, '2 · 9 multiplications for each position', (i, j) => `channel ${i + 1}, position ${j + 1}: ${N3(H[i][j])}`);
    s('Pointwise: mix the channels at every position', 'Y = P H', ['P', 'H'], { Y: [Y, 'three output channels', { ch: [2, 2] }] }, '2 · 3 multiplications for each position', (i, j) => `${N1(P[i][0])} · ${N3(H[0][j])} ${sg(P[i][1], 1)} · ${N3(H[1][j])} = ${N3(Y[i][j])}`);
    s('Count', 'ordinary = k^2 · C_{in} · C_{out},   separable = k^2 · C_{in} + C_{in} · C_{out}', [], { MACs: [[54, 24], 'multiplications for each position in this example', { ty: 'count', c: ['ordinary', 'separable'] }] }, '9 · 2 · 3 = 54;   9 · 2 + 2 · 3 = 24');
    s('The ratio for real widths', 'ρ = @{1}{C_{out}} + @{1}{k^2}', [], { ρ: [C.map(v => 1 / v + 1 / 9), 'separable divided by ordinary', { c: C.map(v => v + ' ch') }] }, 'It approaches 1/9 for wide layers. The price: each depthwise channel has its own range, which is hard on per-tensor quantization.');
  }
});

add('invres', {
  t: 'Inverted residual with squeeze-and-excitation: widen, filter, weigh, narrow',
  task: 'The building block of MobileNetV3 and EfficientNet. A narrow input is widened, filtered depthwise, its channels are weighted by a small network that sees the whole image, and the result is made narrow again.',
  given: () => ({ X: [[[1.0, 0.2, 0.5, 0.8], [0.3, 0.9, 0.4, 0.1]], 'Input: 2 channels × 4 positions (2 × 2).', { d: 1, ch: [2, 2] }], E: [[[0.8, -0.2], [0.1, 0.9], [-0.5, 0.6], [0.7, 0.4]], 'Expansion: 4 × 2.', { d: 1 }], d: [[0.9, 1.1, 0.7, -0.6], 'Depthwise filter, shortened to one weight for each channel.', { d: 1 }], S: [[[0.5, 0.2, -0.3, 0.4]], 'Squeeze weights: 1 × 4.', { d: 1 }], U: [[[1.0], [-0.8], [0.6], [1.5]], 'Excite weights: 4 × 1.', { d: 1 }], P: [[[0.6, -0.1, 0.2, 0.3], [0.1, 0.7, -0.4, 0.2]], 'Projection: 2 × 4, with no activation after it.', { d: 1 }] }),
  run({ X, E, d, S, U, P }, c, s) {
    const r6 = v => clip(v, 0, 6), H = map(mul(E, X), r6), F = H.map((r, i) => r.map(v => r6(v * d[i]))), z = F.map(mean), q = Math.max(0, dot(S[0], z)), hs = v => clip(v + 3, 0, 6) / 6, a = U.map(u => hs(u[0] * q)), G = F.map((r, i) => r.map(v => v * a[i])), Y = plus(mul(P, G), X);
    s('Expand', 'H = ReLU6(E X)', ['E', 'X'], { H: [H, '4 channels', { ch: [2, 2] }] }, 'Wide inside, narrow outside: the opposite of a ResNet bottleneck.');
    s('Filter depthwise', 'F = ReLU6(d · H)', ['d', 'H'], { F: [F, 'filtered channels', { ch: [2, 2] }] }, '');
    s('Squeeze: one number for each channel', 'z_c = mean F_c,   q = ReLU(S z)', ['F', 'S'], { z: [z, 'how strong each channel is over the whole image'], q: [q, 'bottleneck of the small network'] }, '');
    s('Excite: a weight for each channel', 'a = hsigmoid(U q)', ['U', 'q'], { a: [a, 'between 0 and 1'] }, 'hsigmoid(v) = clip(v + 3, 0, 6) / 6 needs no exponential, which suits integer hardware.');
    s('Weigh the channels', 'G = a · F', ['a', 'F'], { G: [G, 'weighted channels', { ch: [2, 2] }] }, '', (i, j) => `${N3(a[i])} · ${N3(F[i][j])} = ${N3(G[i][j])}`);
    s('Project and add the input', 'Y = P G + X', ['P', 'G', 'X'], { Y: [Y, 'narrow output', { ch: [2, 2] }] }, 'No activation at the end: a ReLU on a narrow tensor would destroy information.');
  }
});

add('ghost', {
  t: 'GhostNet and partial convolution: cheap copies of a few real features',
  task: 'Many feature maps look like slightly changed copies of others. GhostNet computes half of the channels with a convolution and makes the rest from them with cheap depthwise filters.',
  given: () => ({ X: [flat(IMG).slice(0, 16), 'Input channel, 4 × 4, flattened.', { d: 0 }], K: [K3(3), 'Primary kernel (real).', {}], D: [K3(0), 'Cheap depthwise kernel (real).', {}] }),
  run({ X, K, D }, c, s) {
    const im = range(4).map(i => X.slice(4 * i, 4 * i + 4)), A = conv(pad(im), K), G = conv(pad(A), D), C = 64, o = 9 * C * C, g = 9 * C * C / 2 + 9 * C / 2, p = 9 * (C / 4) ** 2;
    s('Primary convolution: half of the output channels', 'A = K * X', ['K', 'X'], { A: [A, 'an intrinsic feature map'] }, 'X is laid out as a 4 × 4 image with a border of zeros.');
    s('Cheap operation: the other half', 'G = D * A', ['D', 'A'], { G: [G, 'a “ghost”: made from A by a filter that looks at one channel only'] }, '');
    s('Put them side by side', 'Y = [A | G]', ['A', 'G'], { Y: [[flat(A), flat(G)], 'two output channels', { ch: [4, 4] }] }, '');
    s('Count for a real layer', 'k^2 C^2,   k^2 · @{C^2}{2} + k^2 · @{C}{2},   k^2 · (@{C}{4})^2', [], { MACs: [[o, g, p], 'multiplications for each position with 64 channels', { ty: 'count', c: ['ordinary', 'Ghost', 'PConv'] }] }, 'Partial convolution (FasterNet) filters a quarter of the channels and passes the rest through. It also reads less memory, which depthwise layers do not.');
  }
});

add('nas', {
  t: 'Architecture search with a latency term',
  task: 'Three candidate operations compete for one place in the network. Each has a trainable score. The loss contains the accuracy and the expected time on the target chip, so gradient descent looks for operations that are good and fast.',
  ctl: [{ k: 'λ', label: 'Weight of the latency λ', v: 0.2, o: [[0, '0'], [0.05, '0.05'], [0.2, '0.2'], [0.5, '0.5']] }],
  given: () => ({ α: [[0, 0, 0], 'Trainable score of each candidate.', { d: 2, c: ['3 × 3', '5 × 5', 'skip'] }], ℓ: [[0.62, 0.55, 0.95], 'Task loss with each candidate (example).', { d: 2, c: ['3 × 3', '5 × 5', 'skip'] }], t: [[1.2, 2.6, 0.1], 'Measured latency in ms (example).', { d: 1, c: ['3 × 3', '5 × 5', 'skip'] }] }),
  run({ α, ℓ: l, t }, c, s) {
    const nm = { c: ['3 × 3', '5 × 5', 'skip'] }, f = a => { const p = softmax(a), u = l.map((v, i) => v + c.λ * t[i]), L = dot(p, u); return { p, u, L, g: p.map((v, i) => v * (u[i] - L)) }; }, a = f(α); let A = α; for (let i = 0; i < 200; i++) { const g = f(A).g; A = A.map((v, j) => v - 1 * g[j]); } const b = f(A), k = b.p.indexOf(Math.max(...b.p));
    s('Turn the scores into probabilities', 'p = softmax(α)', ['α'], { p: [a.p, 'how much each candidate is used', nm] }, 'Real searches add Gumbel noise and sample a single operation.');
    s('Expected loss and latency', 'L = Σ_i p_i · (ℓ_i + λ · t_i)', ['p', 'ℓ', 't'], { u: [a.u, 'cost of each candidate, ℓ + λt', nm], L: [a.L, 'objective', { d: 4 }] }, `λ = ${c.λ}`);
    s('Gradient of the scores', 'g_i = p_i · (u_i − L)', ['p', 'u', 'L'], { g: [a.g, 'positive for candidates that are worse than average', { d: 4, ...nm }] }, '', (i, j) => `${N3(a.p[j])} · (${N3(a.u[j])} − ${N3(a.L)}) = ${N4(a.g[j])}`);
    s('Repeat', 'α ← α − η · g', ['α', 'g'], { α: [A], p: [b.p] }, '200 steps. In between, the weights of the candidates are trained as well.');
    s('Keep the winner', 'op = argmax p', ['p'], { op: [['3 × 3', '5 × 5', 'skip'][k], 'the operation that is built into the network', { ty: 'name' }] }, `expected latency ${N2(dot(b.p, t))} ms.  Try other values of λ.`);
  }
});

add('slim', {
  t: 'Slimmable and once-for-all: small networks inside a large one',
  task: 'One weight matrix serves several widths. The narrow network uses the upper-left corner of it. Training makes all corners work, and at run time the device picks the size.',
  ctl: [{ k: 'w', label: 'Width', v: 2, o: [[1, '1/3'], [2, '2/3'], [3, 'full']] }],
  given: () => ({ W: [[[0.8, -0.3, 0.2], [0.1, 0.7, -0.4], [-0.2, 0.3, 0.5]], 'Shared weight: 3 outputs × 3 inputs, most important channels first.', { d: 1 }], x: [[1.0, 0.6, -0.5], 'Input at full width.', { d: 1 }], t: [[0.7, 0.4, -0.1], 'Output of the full network, used as the target.', { d: 1 }] }),
  run({ W, x, t }, c, s) {
    const k = c.w, Ws = W.slice(0, k).map(r => r.slice(0, k)), xs = x.slice(0, k), y = Ws.map(r => dot(r, xs)), e = y.map((v, i) => v - t[i]), G = map(W, (_, i, j) => i < k && j < k ? e[i] * x[j] : 0), S = [1, 2, 3].map(q => W.slice(0, q).map(r => dot(r.slice(0, q), x.slice(0, q)) - 0)), full = map(W, (_, i, j) => sum([1, 2, 3].map(q => i < q && j < q ? (S[q - 1][i] - t[i]) * x[j] : 0)));
    s('Cut out the corner', 'W_k = W[1..k, 1..k],   x_k = x[1..k]', ['W', 'x'], { 'W_k': [Ws, 'weights of this width', { d: 1 }], 'x_k': [xs, 'input of this width', { d: 1 }] }, `k = ${k}`);
    s('Run the small network', 'y = W_k x_k', ['W_k', 'x_k'], { y: [y, 'output'] }, 'Each width has its own BatchNorm statistics, because the features differ.');
    s('Compare with the large one', 'e = y − t[1..k]', ['y', 't'], { e: [e, 'error of the small network'] }, 'Training uses the full network as teacher (the sandwich rule: largest, smallest and two random sizes in every step).');
    s('Gradient for the shared weights', 'G = e x_k^T in the corner, 0 elsewhere', ['e', 'x_k'], { G: [G, 'gradient of this width'] }, '');
    s('Add the gradients of all widths', 'G_{all} = Σ_k G_k,   W ← W − η · G_{all}', ['W'], { 'G_{all}': [full, 'the corner receives gradients from every width'], W: [zip(W, full, (a, b) => a - 0.1 * b), null, { d: 3 }] }, 'η = 0.1.  Once-for-all also shares kernels (3 × 3 inside 7 × 7) and depth.');
  }
});

add('effattn', {
  t: 'Grouped-query attention: several queries share one key and value',
  task: 'Keys and values of all earlier tokens have to stay in memory. If several heads share them, the cache shrinks by that factor, while the number of query heads stays.',
  ctl: [{ k: 'g', label: 'Key-value heads', v: 2, o: [[4, '4 (multi-head)'], [2, '2 (grouped)'], [1, '1 (multi-query)']] }],
  given: c => ({ Q: [[[1.0, 0.2], [0.4, 0.9], [-0.5, 1.1], [0.8, -0.3]], 'Queries of the newest token: 4 heads × 2 numbers.', { d: 1, r: ['head 1', 'head 2', 'head 3', 'head 4'] }], K: [[[0.9, 0.1, 0.2, 1.0, 0.5, 0.4], [0.3, 0.8, 1.1, -0.2, 0.1, 0.6], [0.7, -0.4, 0.0, 0.9, 1.2, 0.3], [-0.1, 0.5, 0.6, 0.6, 0.2, 1.0]].slice(0, c.g), 'Keys of three tokens for each key-value head: 3 × 2 numbers.', { d: 1, ch: [3, 2], r: range(c.g).map(i => 'kv head ' + (i + 1)) }], V: [[[0.5, 0.1, -0.2, 0.7, 0.3, 0.4], [0.2, 0.6, 0.8, 0.0, -0.1, 0.5], [0.4, 0.4, 0.1, -0.3, 0.6, 0.2], [0.0, 0.9, 0.3, 0.1, 0.7, -0.2]].slice(0, c.g), 'Values, in the same layout.', { d: 1, ch: [3, 2], r: range(c.g).map(i => 'kv head ' + (i + 1)) }] }),
  run({ Q, K, V }, c, s) {
    const m = range(4).map(h => Math.floor(h * c.g / 4)), M = k => range(3).map(t => k.slice(2 * t, 2 * t + 2)), Z = Q.map((q, h) => M(K[m[h]]).map(k => dot(k, q) / Math.SQRT2)), A = Z.map(softmax), O = A.map((a, h) => T(M(V[m[h]])).map(v => dot(v, a))), hd = ['head 1', 'head 2', 'head 3', 'head 4'], gb = g => 2 * 80 * g * 128 * 8192 * 2 / 2 ** 30;
    s('Assign the query heads to key-value heads', 'm_h = ⌊h · @{G}{H}⌋', [], { m: [m.map(v => v + 1), 'key-value head that each query head uses', { ty: 'int32', c: hd }] }, `H = 4, G = ${c.g}`);
    s('Scores', 'Z_h = @{K_{m_h} Q_h}{√d}', ['Q', 'K', 'm'], { Z: [Z, 'one row for each query head, one column for each token', { r: hd }] }, '', (i, j) => `@{(${N1(K[m[i]][2 * j])})(${N1(Q[i][0])}) + (${N1(K[m[i]][2 * j + 1])})(${N1(Q[i][1])})}{√2} = ${N3(Z[i][j])}`);
    s('Attention weights', 'A = softmax(Z)', ['Z'], { A: [A, 'heads that share keys still look at different tokens', { r: hd }] }, '');
    s('Output of every head', 'O_h = A_h V_{m_h}', ['A', 'V', 'm'], { O: [O, 'four outputs, joined and projected afterwards', { r: hd }] }, '');
    s('Size of the cache', '2 · layers · G · d_{head} · tokens · 2 bytes', [], { GB: [[gb(64), gb(8), gb(1)], 'cache of a model with 80 layers and heads of 128 numbers at 8,192 tokens, in GiB', { d: 2, c: ['G = 64', 'G = 8', 'G = 1'] }] }, 'Eight key-value heads for 64 query heads, as in Llama 3 70B, save a factor of 8.');
  }
});

/* ------------------------------------------------------------------ dynamic inference */
add('earlyexit', {
  t: 'Early exit: stop when the answer is clear',
  task: 'Small classifiers sit after several layers. If one of them is confident enough, the rest of the network is not run for this image.',
  ctl: [{ k: 'θ', label: 'Entropy limit θ', v: 0.5, o: [[0.2, '0.2 (careful)'], [0.5, '0.5'], [0.9, '0.9 (hasty)']] }],
  given: () => ({ Z: [[[3.1, 0.2, -0.5], [0.8, 0.6, 0.4], [1.9, 1.2, -0.8]], 'Logits of the first exit for three images.', { d: 1, r: ['image 1', 'image 2', 'image 3'] }], 'Z_2': [[[4.2, 0.1, -1.0], [0.3, 3.4, 0.2], [2.8, 0.6, -1.1]], 'Logits of the last exit.', { d: 1, r: ['image 1', 'image 2', 'image 3'] }] }),
  run({ Z, 'Z_2': F }, c, s) {
    const im = ['image 1', 'image 2', 'image 3'], P = Z.map(softmax), H = P.map(p => -sum(p.map(v => v * Math.log(v))) / Math.log(3)), x = H.map(v => v < c.θ ? 1 : 0), am = r => r.indexOf(Math.max(...r)), y = x.map((e, i) => am(e ? Z[i] : F[i]));
    s('Probabilities at the first exit', 'P = softmax(Z)', ['Z'], { P: [P, 'prediction after a third of the layers', { r: im }] }, '');
    s('Measure the doubt', 'H = −@{1}{ln C} Σ_c P_c ln P_c', ['P'], { H: [H, 'entropy from 0 (certain) to 1 (no idea)', { c: im }] }, '', (i, j) => `−(${P[j].map(v => `${N3(v)} · ln ${N3(v)}`).join(' + ')}) / ln 3 = ${N3(H[j])}`);
    s('Decide', 'exit = [H < θ]', ['H'], { exit: [x, '1 if the image leaves here', { ty: 'bool', c: im }] }, `θ = ${c.θ}`);
    s('Answer', 'y = argmax Z  if exit,   argmax Z_2  otherwise', ['exit', 'Z', 'Z_2'], { y: [y.map(v => v + 1), 'predicted class', { ty: 'int32', c: im }] }, `the full network would answer ${F.map(r => am(r) + 1).join(', ')}`);
    s('Average cost', 'cost = mean(exit ? 0.35 : 1)', ['exit'], { cost: [mean(x.map(e => e ? 0.35 : 1)), 'share of the full work, if the first exit comes after 35 % of it', { d: 2 }] }, 'In a batch the slowest image decides, so early exit helps most at batch size 1.');
  }
});

add('tome', {
  t: 'Token merging: join the patches that say the same',
  task: 'Many patches of an image are nearly equal, such as sky. ToMe finds the most similar pairs in every transformer block and merges each pair into one token.',
  ctl: [{ k: 'r', label: 'Pairs to merge', v: 1, o: [[1, '1'], [2, '2']] }],
  given: () => ({ X: [[[1.0, 0.1, 0.2], [0.9, 0.2, 0.1], [0.1, 1.0, 0.3], [0.2, 0.1, 1.0], [0.0, 0.9, 0.4], [0.8, 0.0, 0.7]], 'Six tokens × 3 features.', { d: 1, r: range(6).map(i => 'token ' + (i + 1)) }], z: [[1, 1, 1, 1, 1, 1], 'How many patches each token already stands for.', { ty: 'int32' }] }),
  run({ X, z }, c, s) {
    const N = X.map(r => r.map(v => v / norm(r))), a = [0, 2, 4], b = [1, 3, 5], S = a.map(i => b.map(j => dot(N[i], N[j]))), bj = S.map(r => r.indexOf(Math.max(...r))), sc = S.map((r, i) => r[bj[i]]), od = [0, 1, 2].sort((p, q) => sc[q] - sc[p]).slice(0, c.r), out = [], sz = [], lab = []; a.forEach((i, p) => { if (!od.includes(p)) { out.push(X[i]); sz.push(z[i]); lab.push(String(i + 1)); } });
    b.forEach((j, q) => { const src = od.filter(p => bj[p] === q).map(p => a[p]), all = [j, ...src], t = sum(all.map(k => z[k])); out.push(X[0].map((_, d) => sum(all.map(k => z[k] * X[k][d])) / t)); sz.push(t); lab.push(all.sort((x, y) => x - y).map(k => k + 1).join('+')); });
    s('Split the tokens into two sets', 'A = tokens 1, 3, 5,   B = tokens 2, 4, 6,   each divided by its length', ['X'], { A: [a.map(i => N[i]), 'normalised tokens of set A', { r: ['1', '3', '5'] }], B: [b.map(i => N[i]), 'normalised tokens of set B', { r: ['2', '4', '6'] }] }, 'Real ToMe compares the keys of the attention layer.');
    s('Compare every pair', 'S = A B^T', ['A', 'B'], { S: [S, 'cosine similarity; the best partner of each A-token is framed', { r: ['1', '3', '5'], c: ['2', '4', '6'], hl: (i, j) => bj[i] === j }] }, '');
    s('Choose the most similar pairs', 'pairs = top-r of max_j S_{ij}', ['S'], { pairs: [od.map(p => `${a[p] + 1} → ${b[bj[p]] + 1}`), 'tokens of A that are merged into B', { ty: 'pair' }] }, `r = ${c.r}`);
    s('Merge with a weighted mean', 'x_{new} = @{Σ z_i X_i}{Σ z_i}', ['X', 'z', 'pairs'], { "X'": [out, `${out.length} tokens go on to the next block`, { d: 2, r: lab }], "z'": [sz, 'patches behind each token', { ty: 'int32', c: lab }] }, '');
    s('Keep the attention fair', "attention = softmax(@{Q K^T}{√d} + ln z')", ["z'"], { ln: [sz.map(Math.log), 'added to the scores, so that a merged token counts as often as its patches', { d: 3, c: lab }] }, `attention cost falls with the square of the count: (${out.length}/6)^2 = ${N2((out.length / 6) ** 2)}`);
  }
});

add('featcache', {
  t: 'Feature caching in diffusion: reuse what hardly changes',
  task: 'Neighbouring denoising steps produce almost the same features deep inside the network. TeaCache watches how much the input of the network changes, and runs the full network only when the change has added up.',
  ctl: [{ k: 'δ', label: 'Threshold δ', v: 0.25, o: [[0.1, '0.10'], [0.25, '0.25'], [0.5, '0.50']] }],
  given: () => ({ E: [[[1.0, 0.8, -0.5], [0.95, 0.85, -0.48], [0.88, 0.9, -0.4], [0.7, 1.0, -0.2], [0.65, 1.02, -0.17], [0.6, 1.1, -0.1]], 'Input of the network (after the time embedding) at six steps.', { d: 2, r: range(6).map(i => 'step ' + (i + 1)) }], F: [[2.0, 1.9, 1.75, 1.4, 1.33, 1.2], 'What the full network would return at each step (one number here).', { d: 2 }] }),
  run({ E, F }, c, s) {
    const d = E.map((r, t) => t ? sum(r.map((v, i) => Math.abs(v - E[t - 1][i]))) / sum(E[t - 1].map(Math.abs)) : 0), cc = range(6).map(i => 'step ' + (i + 1)); let acc = 0, ca = null; const A = [], run = [], O = [], st = []; d.forEach((v, t) => { acc += v; if (!t || acc >= c.δ) { A.push(acc); acc = 0; ca = F[t]; run.push(1); } else { A.push(acc); run.push(0); } O.push(ca); st.push(ca); });
    s('Relative change of the input', 'd_t = @{Σ|E_t − E_{t−1}|}{Σ|E_{t−1}|}', ['E'], { d: [d, 'cheap to compute: no layer has to run', { c: cc }] }, '');
    s('Add up the change since the last full run', 'a_t = a_{t−1} + d_t,   back to 0 after a full run', ['d'], { a: [A, 'accumulated change', { c: cc }] }, '');
    s('Decide', 'run_t = [a_t ≥ δ]', ['a'], { run: [run, '1: run the full network; 0: use the cache', { ty: 'bool', c: cc }] }, `δ = ${c.δ}: ${sum(run)} of 6 steps are computed`);
    s('Use the cache in between', 'o_t = F_t  if run_t,   o_{last run}  otherwise', ['run', 'F'], { o: [O, 'output that the sampler receives', { d: 2, c: cc }] }, '');
    s('Compare', 'e = o − F', ['o', 'F'], { e: [O.map((v, t) => v - F[t]), 'error of each step', { d: 2, c: cc }] }, `speed-up about ${N1(6 / sum(run))}×. TeaCache caches the difference between output and input, which is even more stable.`);
  }
});

add('specdec', {
  t: 'Speculative decoding: guess with a small model, check with the large one',
  task: 'A small model proposes several words. The large model grades all of them in one forward pass. A rule for accepting and resampling makes sure that the text follows exactly the distribution of the large model.',
  ctl: [{ k: 'u', label: 'Random numbers', v: 0, o: [[0, 'draw 1'], [1, 'draw 2'], [2, 'draw 3']] }],
  given: c => ({ q: [[[0.6, 0.2, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.3, 0.3, 0.3, 0.1]], 'Small model: probabilities at three positions.', { d: 2, c: ['the', 'boat', 'sails', 'far'], fix: 1 }], p: [[[0.7, 0.1, 0.1, 0.1], [0.3, 0.4, 0.2, 0.1], [0.05, 0.05, 0.6, 0.3]], 'Large model: probabilities at the same positions, from one pass.', { d: 2, c: ['the', 'boat', 'sails', 'far'], fix: 1 }], x: [[0, 1, 0], 'Words that the small model drew (index).', { ty: 'int32', fix: 1 }], u: [[[0.35, 0.42, 0.61], [0.8, 0.9, 0.1], [0.2, 0.3, 0.05]][c.u], 'Random numbers between 0 and 1.', { d: 2, fix: 1 }] }),
  run({ q, p, x, u }, c, s) {
    const V = ['the', 'boat', 'sails', 'far'], a = x.map((w, i) => Math.min(1, p[i][w] / q[i][w])), ok = a.map((v, i) => u[i] < v ? 1 : 0), k = ok.indexOf(0) < 0 ? 3 : ok.indexOf(0), r = k < 3 ? p[k].map((v, i) => Math.max(0, v - q[k][i])) : [0, 0, 0, 1], rn = r.map(v => v / sum(r)), nx = rn.indexOf(Math.max(...rn)), al = q.map((r, i) => sum(r.map((v, j) => Math.min(v, p[i][j]))));
    s('Compare the two models on each proposed word', 'a_i = min(1, @{p_i[x_i]}{q_i[x_i]})', ['p', 'q', 'x'], { a: [a, 'chance of accepting each word', { c: x.map(w => V[w]) }] }, '', (i, j) => `min(1, @{${N2(p[j][x[j]])}}{${N2(q[j][x[j]])}}) = ${N3(a[j])}`);
    s('Draw', 'ok_i = [u_i < a_i]', ['u', 'a'], { ok: [ok, '1 if the word passes', 'bool'] }, '');
    s('Keep everything before the first rejection', 'k = position of the first 0 in ok', ['ok'], { k: [k, 'number of accepted words', 'int32'] }, `accepted: ${x.slice(0, k).map(w => V[w]).join(' ') || 'nothing'}`);
    s(k < 3 ? 'Repair the rejected position' : 'All accepted: one more word for free', k < 3 ? 'r = @{max(0, p_k − q_k)}{Σ max(0, p_k − q_k)}' : 'r = p at the next position', k < 3 ? ['p', 'q', 'k'] : ['k'], { r: [rn, k < 3 ? 'what the large model wanted and the small one gave too rarely' : 'distribution for the extra word (example)', { c: V }], next: [V[nx], 'word drawn from r; the most likely one is taken here', { ty: 'word' }] }, `new text: ${[...x.slice(0, k), nx].map(w => V[w]).join(' ')}`);
    s('How many words does a pass bring?', 'α_i = Σ_w min(p_i[w], q_i[w])', ['p', 'q'], { α: [al, 'chance that a proposal is accepted at each position'] }, `expected words for each pass of the large model: 1 + α_1 + α_1α_2 + α_1α_2α_3 = ${N2(1 + al[0] + al[0] * al[1] + al[0] * al[1] * al[2])}`);
  }
});

add('kvevict', {
  t: 'KV eviction: forget the tokens nobody looks at',
  task: 'The cache of a long conversation does not fit any more. H2O keeps the tokens that have received the most attention so far, together with the most recent ones.',
  ctl: [{ k: 'k', label: 'Tokens to keep', v: 4, o: [[3, '3'], [4, '4'], [5, '5']] }],
  given: () => ({ A: [[[1, 0, 0, 0, 0, 0], [0.6, 0.4, 0, 0, 0, 0], [0.5, 0.1, 0.4, 0, 0, 0], [0.45, 0.05, 0.3, 0.2, 0, 0], [0.4, 0.05, 0.3, 0.05, 0.2, 0], [0.35, 0.05, 0.3, 0.05, 0.05, 0.2]], 'Attention so far: row = token that looks, column = token that is looked at.', { d: 2, r: range(6).map(i => 't ' + (i + 1)), c: range(6).map(i => 't ' + (i + 1)) }], Z: [[2.0, -0.4, 1.7, 0.1, 0.3, 1.0], 'Scores of the next token over all six.', { d: 1 }] }),
  run({ A, Z }, c, s) {
    const cc = range(6).map(i => 't ' + (i + 1)), S = T(A).map(sum), re = [4, 5], hv = [0, 1, 2, 3].sort((a, b) => S[b] - S[a]).slice(0, c.k - 2), kp = [...hv, ...re].sort((a, b) => a - b), p = softmax(Z), pk = softmax(kp.map(i => Z[i]));
    s('Add up the attention each token received', 'S_j = Σ_i A_{ij}', ['A'], { S: [S, 'score of each cached token', { d: 2, c: cc }] }, 'The first token collects a lot: it acts as a sink.');
    s('Always keep the newest', 'N = last two tokens', [], { N: [re.map(i => i + 1), 'recent tokens', 'int32'] }, 'Their scores are still small, because few tokens have seen them.');
    s('Fill up with the heavy hitters', 'K = N + tokens with the largest S', ['S', 'N'], { K: [kp.map(i => i + 1), 'tokens that stay in the cache', 'int32'] }, `${c.k} of 6`);
    s('Attend over what is left', 'p_K = softmax(Z[K])', ['Z', 'K'], { 'p_K': [pk, 'attention of the next token', { c: kp.map(i => 't ' + (i + 1)) }] }, `with the full cache: ${list(p, 3)}`);
    s('What was lost', 'm = Σ_{j not in K} softmax(Z)_j', ['Z', 'K'], { m: [sum(p.filter((_, i) => !kp.includes(i))), 'attention that would have gone to evicted tokens'] }, 'SnapKV decides once, after the prompt, from the attention of its last tokens.');
  }
});

/* ------------------------------------------------------------------ graphs and hardware */
add('fusion', {
  t: 'Operator fusion: one loop instead of three',
  task: 'Convolution, bias and ReLU as separate operations write their results to memory and read them back. A fused kernel keeps each value in a register until it is finished.',
  given: () => ({ a: [[5.2, -1.4, 0.8, 3.1, -0.2, 2.6], 'Result of the multiply-accumulate loop, before bias.', { d: 1 }], b: [-0.5, 'Bias.', { d: 1 }], c: [3, 'Upper clip of the activation.', { d: 1 }] }),
  run({ a, b, c: hi }, c, s) {
    const t1 = a.map(v => v + b), t2 = t1.map(v => Math.max(0, v)), y = t2.map(v => Math.min(v, hi));
    s('Separate operation 1', 't_1 = a + b', ['a', 'b'], { 't_1': [t1, 'intermediate tensor in memory', { d: 1 }] }, '');
    s('Separate operation 2', 't_2 = max(t_1, 0)', ['t_1'], { 't_2': [t2, 'second intermediate tensor', { d: 1 }] }, '');
    s('Separate operation 3', 'y = min(t_2, c)', ['t_2', 'c'], { y: [y, 'output', { d: 1 }] }, 'Every tensor was written once and read once.');
    s('Fused', 'y_f = min(max(a + b, 0), c)', ['a', 'b', 'c'], { 'y_f': [y, 'the same output from one loop, with no intermediate tensor', { d: 1 }] }, '', (i, j) => `min(max(${N1(a[j])} ${sg(b, 1)}, 0), ${N1(hi)}) = ${N1(y[j])}`);
    const N = 64 * 56 * 56; s('Count the memory traffic of a real layer', 'bytes = (reads + writes) · N', [], { MB: [[6 * N * 4 / 1e6, 2 * N * 4 / 1e6], 'megabytes moved for 64 × 56 × 56 float32 values', { d: 2, c: ['separate', 'fused'] }] }, `3 reads and 3 writes against 1 and 1, for ${N} values. In int8, clip and rounding are fused as well, so only one rounding happens.`);
  }
});

add('constfold', {
  t: 'Constant folding, common subexpressions and dead code',
  task: 'The exported graph contains work whose result is already known, work that is done twice, and work that nobody reads. Three simple passes remove it.',
  given: () => ({ w: [[0.5, -1.0, 2.0], 'A weight: a constant.', { d: 1 }], g: [0.4, 'Another constant.', { d: 1 }], x: [[1.0, 2.0, 0.5], 'The input, known only at run time.', { d: 1 }] }),
  run({ w, g, x }, c, s) {
    const k = w.map(v => v * g + 1), u = x.map((v, i) => v * k[i]), y = u.map(v => 2 * v), ops = [['mul', 'w, g', 'k_0'], ['add', 'k_0, 1', 'k'], ['mul', 'x, k', 'u'], ['mul', 'x, k', 'u_2'], ['add', 'u, u_2', 'y'], ['exp', 'x', 'd']];
    s('The graph as exported', 'k_0 = w · g,   k = k_0 + 1,   u = x · k,   u_2 = x · k,   y = u + u_2,   d = e^{x}', ['w', 'g', 'x'], { graph: [ops, 'six operations; d is never used', { ty: 'graph', c: ['op', 'reads', 'writes'] }], y: [y, 'output', { d: 2 }] }, '');
    s('Constant folding: compute what is known', 'k = w · g + 1', ['w', 'g'], { k: [k, 'a new constant, stored in the file', { d: 2 }], graph: [ops.slice(2)] }, 'Two operations gone. The input x is not needed for this.', (i, j) => `${N1(w[j])} · ${N1(g)} + 1 = ${N2(k[j])}`);
    s('Common subexpressions: compute equal things once', 'u_2 = u', ['graph'], { graph: [[['mul', 'x, k', 'u'], ['add', 'u, u', 'y'], ['exp', 'x', 'd']]] }, 'Same operation, same inputs, same attributes: the second copy is dropped and its readers are redirected.');
    s('Dead code: walk back from the outputs', 'live = everything that y needs', ['graph'], { live: [[1, 1, 0], '1 if the operation can be reached from y', 'bool'], graph: [[['mul', 'x, k', 'u'], ['add', 'u, u', 'y']]] }, 'exp is not reachable.');
    s('Run what is left', 'u = x · k,   y = u + u', ['x', 'k'], { u: [u, 'intermediate', { d: 2 }], y: [y] }, 'Two operations instead of six, and the same output.');
  }
});

add('layout', {
  t: 'Layout transforms: put together what is used together',
  task: 'The same tensor can lie in memory channel by channel (NCHW), pixel by pixel (NHWC) or in small channel blocks (NCHWc). A convolution reads all channels of one pixel, so the order decides how much each memory access brings.',
  ctl: [{ k: 'l', label: 'Layout', v: 'nhwc', o: [['nchw', 'NCHW'], ['nhwc', 'NHWC'], ['c2', 'NCHW2c (blocked)']] }],
  given: () => ({ X: [[[11, 12, 13, 14], [21, 22, 23, 24], [31, 32, 33, 34], [41, 42, 43, 44]], 'Four channels × 4 pixels (2 × 2). 23 means channel 2, pixel 3.', { ty: 'int32', ch: [2, 2], fix: 1 }] }),
  run({ X }, c, s) {
    const ad = (ch, p) => c.l === 'nchw' ? ch * 4 + p : c.l === 'nhwc' ? p * 4 + ch : (ch >> 1) * 8 + p * 2 + (ch & 1), M = Array(16).fill(0), Ad = map(X, (v, i, j) => ad(i, j)); map(X, (v, i, j) => { M[ad(i, j)] = v; }); const t = range(4).map(i => ad(i, 1)), ln = [...new Set(t.map(a => Math.floor(a / 4)))], f = { nchw: 'a = c · 4 + p', nhwc: 'a = p · 4 + c', c2: 'a = ⌊c/2⌋ · 8 + p · 2 + (c mod 2)' }[c.l];
    s('Address of every element', f, ['X'], { a: [Ad, 'position in memory', { ty: 'int32', ch: [2, 2] }] }, 'c = channel, p = pixel, both counted from 0', (i, j) => `channel ${i}, pixel ${j} → ${Ad[i][j]}`);
    s('Write it out', 'M[a] = X', ['X', 'a'], { M: [range(4).map(i => M.slice(4 * i, 4 * i + 4)), 'memory, one cache line of 4 elements in each row', { ty: 'int32', r: range(4).map(i => 'line ' + i) }] }, '');
    s('A 1 × 1 convolution reads pixel 2', 'read = a[:, pixel 2]', ['a'], { read: [t, 'addresses of its four channels', 'int32'] }, '');
    s('Count the cache lines', 'lines = distinct ⌊read / 4⌋', ['read'], { lines: [ln, 'cache lines that must be loaded', 'int32'] }, `${ln.length} line${ln.length > 1 ? 's' : ''} for 4 useful values. A blocked layout uses a block as wide as a vector register (8 or 16).`);
  }
});

add('winograd', {
  t: 'Winograd: fewer multiplications for a 3-tap filter',
  task: 'Two outputs of a filter with three weights normally take six multiplications. Winograd transforms input and filter with additions, multiplies four numbers, and transforms back. In two dimensions 36 multiplications become 16.',
  given: () => ({ d: [[1.0, 2.0, -1.0, 3.0], 'Four neighbouring inputs.', { d: 1 }], g: [[-0.453, -1.476, -0.885], 'The middle row of a real ResNet-18 kernel.', {}] }),
  run({ d, g }, c, s) {
    const B = [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], G = [[1, 0, 0], [.5, .5, .5], [.5, -.5, .5], [0, 0, 1]], A = [[1, 1, 1, 0], [0, 1, -1, -1]], u = B.map(r => dot(r, d)), v = G.map(r => dot(r, g)), m = u.map((x, i) => x * v[i]), y = A.map(r => dot(r, m)), yd = [dot(d.slice(0, 3), g), dot(d.slice(1), g)];
    s('Transform the input', 'B = the input matrix of F(2, 3),   u = B d', ['d'], { B: [B, 'only 0 and ±1: no multiplication', { ty: 'int32' }], u: [u, 'transformed input'] }, '', { u: (i, j) => `row ${j + 1} of B times d = ${N3(u[j])}` });
    s('Transform the filter, once', 'G = the filter matrix of F(2, 3),   v = G g', ['g'], { G: [G, 'filter matrix', { d: 1 }], v: [v, 'transformed filter; computed before deployment'] }, '');
    s('Multiply element by element', 'm = u · v', ['u', 'v'], { m: [m, 'four products'] }, '4 multiplications instead of 6', (i, j) => `${N3(u[j])} · ${N3(v[j])} = ${N3(m[j])}`);
    s('Transform back', 'A = the output matrix of F(2, 3),   y = A m', ['m'], { A: [A, 'again only 0 and ±1', { ty: 'int32' }], y: [y, 'two outputs'] }, '');
    s('Check', 'y_d = [Σ d_{1..3} · g,   Σ d_{2..4} · g]', ['d', 'g'], { 'y_d': [yd, 'direct computation with 6 multiplications'] }, `largest difference ${n(amax(y.map((v, i) => v - yd[i])), 12)}`);
    s('What happens to the range', 'max|u| / max|d|', ['u', 'd'], { grow: [2, 'the transformed input can be twice as large, and four times in two dimensions', { d: 0 }] }, 'That costs int8 one or two bits, so quantized Winograd needs care.');
  }
});

add('memplan', {
  t: 'Memory planning: tensors take turns in one arena',
  task: 'A tensor needs memory only from the step that writes it to the last step that reads it. Tensors that never live at the same time can share an address.',
  ctl: [{ k: 'o', label: 'Order of placement', v: 'size', o: [['size', 'Largest first'], ['time', 'In order of execution']] }],
  given: () => ({ z: [[64, 128, 128, 32, 64, 16], 'Size of each tensor in KB.', { ty: 'count', c: ['A', 'B', 'C', 'D', 'E', 'F'] }], w: [[0, 1, 2, 3, 4, 5], 'Step that writes it.', { ty: 'int32', c: ['A', 'B', 'C', 'D', 'E', 'F'] }], r: [[1, 2, 3, 5, 5, 6], 'Last step that reads it.', { ty: 'int32', c: ['A', 'B', 'C', 'D', 'E', 'F'] }] }),
  run({ z, w, r }, c, s) {
    const nm = ['A', 'B', 'C', 'D', 'E', 'F'], L = z.map((_, i) => range(7).map(t => t >= w[i] && t <= r[i] ? z[i] : 0)), pk = Math.max(...range(7).map(t => sum(L.map(x => x[t])))), od = range(6).sort((a, b) => c.o === 'size' ? z[b] - z[a] || a - b : w[a] - w[b]), of = Array(6).fill(0), dn = []; od.forEach(i => { const cf = dn.filter(j => !(r[j] < w[i] || r[i] < w[j])).sort((a, b) => of[a] - of[b]); let p = 0; cf.forEach(j => { if (p + z[i] > of[j] && p < of[j] + z[j]) p = of[j] + z[j]; }); of[i] = p; dn.push(i); }); const tot = Math.max(...of.map((v, i) => v + z[i]));
    s('Draw the lifetimes', 'L_{i,t} = z_i  while  w_i ≤ t ≤ r_i', ['z', 'w', 'r'], { L: [L, 'KB held by each tensor at each step', { ty: 'count', r: nm, c: range(7).map(t => 't ' + t) }] }, '');
    s('Lower bound', 'peak = max_t Σ_i L_{it}', ['L'], { peak: [pk, 'no plan can need less than this', { ty: 'count' }] }, `without sharing: ${sum(z)} KB`);
    s('Choose an order', 'π = order of placement', ['z', 'w'], { π: [od.map(i => nm[i]), 'which tensor gets its place first', { ty: 'name' }] }, '');
    s('Place each tensor at the lowest free address', 'o_i = lowest offset free of every tensor alive at the same time', ['π', 'z', 'w', 'r'], { o: [of, 'offset in the arena in KB', { ty: 'count', c: nm }] }, '', (i, j) => `${nm[j]} occupies ${of[j]} to ${of[j] + z[j]} KB from step ${w[j]} to ${r[j]}`);
    s('Size of the arena', 'arena = max_i (o_i + z_i)', ['o', 'z'], { arena: [tot, 'memory to reserve once, at start-up', { ty: 'count' }] }, `${tot} KB, against ${pk} KB at best and ${sum(z)} KB without sharing`);
  }
});

add('patchinf', {
  t: 'Patch-based inference: run the first layers piece by piece',
  task: 'On a microcontroller the first feature maps are the largest. MCUNetV2 computes them one patch at a time. Each patch has to be read with a border, so some pixels are computed twice.',
  ctl: [{ k: 'p', label: 'Patches on each side', v: 2, o: [[1, '1 (whole image)'], [2, '2 × 2'], [4, '4 × 4']] }],
  given: () => ({ h: [[128, 128, 64], 'Side of the input, and of the feature maps after layer 1 and layer 2.', { ty: 'count', c: ['input', 'layer 1', 'layer 2'] }], C: [[3, 16, 24], 'Channels.', { ty: 'count', c: ['input', 'layer 1', 'layer 2'] }] }),
  run({ h, C }, c, s) {
    const o = h[2] / c.p, b2 = c.p > 1 ? 2 : 0, i1 = Math.min(h[1], o * 2 + b2), i0 = Math.min(h[0], i1 + b2), full = Math.max(h[0] ** 2 * C[0] + h[1] ** 2 * C[1], h[1] ** 2 * C[1] + h[2] ** 2 * C[2]) / 1024, pt = (Math.max(i0 ** 2 * C[0] + i1 ** 2 * C[1], i1 ** 2 * C[1] + o ** 2 * C[2]) + h[2] ** 2 * C[2]) / 1024, ov = i1 ** 2 * c.p ** 2 / h[1] ** 2;
    s('Memory for the whole image', 'M_{full} = max over layers of (input + output)', ['h', 'C'], { 'M_{full}': [full, 'KB in int8, at the worst layer', { d: 0 }] }, `128 · 128 · 3 + 128 · 128 · 16 = ${n((h[0] ** 2 * C[0] + h[1] ** 2 * C[1]) / 1024, 0)} KB;   128 · 128 · 16 + 64 · 64 · 24 = ${n((h[1] ** 2 * C[1] + h[2] ** 2 * C[2]) / 1024, 0)} KB`);
    s('Choose an output patch', 'o = @{h_2}{p}', ['h'], { o: [o, 'side of one patch at layer 2', { ty: 'count' }] }, `p = ${c.p}`);
    s('Walk back through the layers', 'i_1 = 2o + 2,   i_0 = i_1 + 2', ['o'], { i: [[i0, i1], 'side of the input region and of the layer 1 region that this patch needs', { ty: 'count', c: ['input', 'layer 1'] }] }, 'Layer 2 has stride 2, and both layers have 3 × 3 kernels, so the region grows. The numbers are for a patch with neighbours on both sides.');
    s('Memory for one patch', 'M_{patch} = max(input + output of a patch) + whole layer 2', ['h', 'C', 'i', 'o'], { 'M_{patch}': [c.p === 1 ? full : pt, 'KB; the results of all patches are collected at layer 2', { d: 0 }] }, `${n(full / (c.p === 1 ? full : pt), 1)}× less than for the whole image`);
    s('Extra work', 'ρ = @{p^2 · i_1^2}{h_1^2}', ['i', 'h'], { ρ: [ov, 'computed area of layer 1 relative to the whole', { d: 3 }] }, `${N1(100 * (ov - 1))} % of the layer is computed twice at most. More patches save memory and cost time.`);
  }
});

add('partition', {
  t: 'Graph partitioning: which processor runs which layer',
  task: 'A phone has a CPU, a GPU and an NPU. The NPU is fast but does not support everything, and moving a tensor between processors takes time. Dynamic programming finds the best assignment along a chain of layers.',
  ctl: [{ k: 'x', label: 'Cost of a transfer', v: 2, o: [[0, '0 ms'], [2, '2 ms'], [6, '6 ms']] }],
  given: () => ({ t: [[[6, 8, 5, 9, 4], [3, 4, 4, 5, 3], [1, 1, 99, 1, 1]], 'Time of each layer on each processor in ms; 99 means not supported (example figures).', { d: 0, r: ['CPU', 'GPU', 'NPU'], c: ['conv 1', 'conv 2', 'custom', 'conv 3', 'fc'] }] }),
  run({ t }, c, s) {
    const P = ['CPU', 'GPU', 'NPU'], L = t[0].length, lc = ['conv 1', 'conv 2', 'custom', 'conv 3', 'fc'], B = range(3).map(() => Array(L).fill(0)), F = range(3).map(() => Array(L).fill(0)); for (let j = 0; j < L; j++) for (let i = 0; i < 3; i++) { let b = 1e9, a = 0; if (!j) { b = 0; a = i; } else for (let q = 0; q < 3; q++) { const v = B[q][j - 1] + (q !== i ? c.x : 0); if (v < b) { b = v; a = q; } } B[i][j] = b + t[i][j]; F[i][j] = a; }
    let p = range(3).reduce((a, i) => B[i][L - 1] < B[a][L - 1] ? i : a, 0); const pa = [p]; for (let j = L - 1; j > 0; j--) { p = F[p][j]; pa.unshift(p); } const sw = pa.slice(1).filter((v, i) => v !== pa[i]).length;
    s('Greedy choice, for comparison', 'g_j = argmin_i t_{ij}', ['t'], { g: [range(L).map(j => P[range(3).reduce((a, i) => t[i][j] < t[a][j] ? i : a, 0)]), 'fastest processor for each layer', { ty: 'name', c: lc }] }, 'It ignores the transfers.');
    s('Best time to finish layer j on processor i', 'B_{ij} = t_{ij} + min_q (B_{q,j−1} + x · [q ≠ i])', ['t'], { B: [B, 'filled from left to right', { d: 0, r: P, c: lc, hl: (i, j) => pa[j] === i }] }, `x = ${c.x} ms`, (i, j) => j ? `${N0(t[i][j])} + ${N0(B[i][j] - t[i][j])}, coming from ${P[F[i][j]]}` : `${N0(t[i][j])}`);
    s('Remember where the minimum came from', 'F_{ij} = argmin_q', ['B'], { F: [map(F, v => P[v]), 'processor of the layer before', { ty: 'name', r: P, c: lc }] }, '');
    s('Walk back from the end', 'path: start at min B in the last column, follow F', ['B', 'F'], { path: [pa.map(v => P[v]), 'assignment of the layers (framed in B)', { ty: 'name', c: lc }] }, `total ${N0(Math.min(...B.map(r => r[L - 1])))} ms with ${sw} transfer${sw === 1 ? '' : 's'};  GPU alone ${N0(sum(t[1]))} ms`);
  }
});

add('autotune', {
  t: 'Kernel auto-tuning: measure, do not guess',
  task: 'The best tile size for a matrix product depends on the cache and the chip. A tuner tries many sizes, times each on the device, and stores the winner. Here a simple cost model takes the place of the stopwatch.',
  ctl: [{ k: 'c', label: 'Cache size', v: 32, o: [[8, '8 KB'], [32, '32 KB'], [128, '128 KB']] }],
  given: () => ({ τ: [[8, 16, 32, 64, 128], 'Candidate tile sizes for a 128 × 128 float32 product.', { ty: 'count' }] }),
  run({ τ: tl }, c, s) {
    const N = 128, wk = tl.map(t => 3 * t * t * 4 / 1024), fit = wk.map(v => v <= c.c ? 1 : 0), ms = tl.map((t, i) => fit[i] ? 3 * N ** 3 / (t * 16) : N ** 3 / 16 * 2), cy = tl.map((t, i) => N ** 3 / 16 + 10 * ms[i] + (N / t) ** 3 * 40), b = cy.indexOf(Math.min(...cy)), cc = tl.map(t => t + ' × ' + t);
    s('Memory that one tile touches', 'w = 3 · τ^2 · 4 bytes', ['τ'], { w: [wk, 'three tiles (A, B, C) in KB', { d: 2, c: cc }] }, '', (i, j) => `3 · ${tl[j]}^2 · 4 / 1024 = ${N2(wk[j])} KB`);
    s('Does it fit into the cache?', 'fit = [w ≤ cache]', ['w'], { fit: [fit, '1 if it does', { ty: 'bool', c: cc }] }, `cache ${c.c} KB`);
    s('Cache lines to load', 'm = @{3 N^3}{16 τ}  if it fits,   @{2 N^3}{16}  if not', ['τ', 'fit'], { m: [ms, 'misses in this model; a line holds 16 floats', { ty: 'count', c: cc }] }, '');
    s('Estimate the time', 'T = arithmetic + 10 · m + overhead of the tiles', ['m', 'τ'], { T: [cy.map(v => v / 1000), 'thousand cycles; the framed size wins', { d: 0, c: cc, hl: (i, j) => j === b }] }, 'Small tiles have much loop overhead, large ones miss the cache.');
    s('Store the winner', 'τ* = argmin T', ['T', 'τ'], { 'τ*': [tl[b], 'written to a table for this chip and this shape', { ty: 'count' }] }, 'Real tuners measure, because no model knows every prefetcher.');
  }
});

add('dataflow', {
  t: 'Spatial dataflow: every layer gets its own engine',
  task: 'On an FPGA all layers can run at the same time, each on its own hardware. The slowest one sets the pace. Folding decides how many multipliers each layer gets.',
  ctl: [{ k: 'F', label: 'Multipliers available', v: 64, o: [[32, '32'], [64, '64'], [128, '128']] }],
  given: () => ({ M: [[7200, 14400, 28800, 3600], 'Multiplications of each layer for one image.', { ty: 'count', c: ['conv 1', 'conv 2', 'conv 3', 'fc'] }] }),
  run({ M }, c, s) {
    const cc = ['conv 1', 'conv 2', 'conv 3', 'fc'], p = [1, 1, 1, 1], cy = () => M.map((m, i) => m / p[i]); const c0 = cy(), log = []; for (let k = 0; k < 40; k++) { const q = cy(), b = q.indexOf(Math.max(...q)); if (sum(p) + p[b] > c.F) break; p[b] *= 2; log.push(cc[b]); } const q = cy(), II = Math.max(...q);
    s('Start with one multiplier for each layer', 'c = @{M}{p},   p = 1', ['M'], { p: [[1, 1, 1, 1], 'multipliers of each layer', { ty: 'count', c: cc }], c: [c0, 'clock cycles for one image', { ty: 'count', c: cc }] }, '');
    s('Double the slowest layer, again and again', 'p_i ← 2 · p_i   for i = argmax c,   while Σ p ≤ F', ['p', 'c'], { p: [p.slice()], c: [q] }, `F = ${c.F}.  Order: ${log.join(', ')}`, { c: (i, j) => `${M[j]} / ${p[j]} = ${N0(q[j])}` });
    s('The slowest layer sets the pace', 'II = max c', ['c'], { II: [II, 'a new image can enter every II cycles', { ty: 'count' }] }, `at 200 MHz: ${N0(200e6 / II)} images per second`);
    s('How busy is each engine?', 'u = @{c}{II}', ['c', 'II'], { u: [q.map(v => v / II), 'share of the time each layer works', { d: 2, c: cc }] }, 'A balanced design has values near 1 everywhere.');
    s('Latency of one image', 't ≤ Σ c', ['c'], { t: [sum(q), 'cycles if each layer waited for the one before; streaming overlaps them, so the real value is lower', { ty: 'count' }] }, `${sum(p)} multipliers in use`);
  }
});

add('npusched', {
  t: 'NPU scheduling: tile the layer to fit the local memory',
  task: 'An NPU works on tiles that fit into its small fast memory. While one tile is computed, the next is loaded. The tile height decides whether the arithmetic or the memory is the limit.',
  ctl: [{ k: 'h', label: 'Rows in a tile', v: 14, o: [[4, '4'], [14, '14'], [28, '28'], [56, '56']] }],
  given: () => ({ sh: [[56, 56, 64, 64], 'Layer: height, width, input channels, output channels (3 × 3, int8).', { ty: 'count', c: ['H', 'W', 'C in', 'C out'] }], hw: [[256, 1024, 16], 'NPU: local memory in KB, multiplications per cycle, bytes per cycle from main memory.', { ty: 'count', c: ['KB', 'MAC/cycle', 'B/cycle'] }] }),
  run({ sh, hw }, c, s) {
    const [H, W, Ci, Co] = sh, k = Math.ceil(H / c.h), inp = Math.min(c.h + 2, H) * W * Ci, out = c.h * W * Co, wt = 9 * Ci * Co, need = (2 * inp + 2 * out + wt) / 1024, ok = need <= hw[0] ? 1 : 0, tc = c.h * W * 9 * Ci * Co / hw[1], td = (inp + out) / hw[2], tt = k * Math.max(tc, td);
    s('Size of one tile', 'I = (h + 2) · W · C_{in},   O = h · W · C_{out},   K = 9 · C_{in} · C_{out}', ['sh'], { B: [[inp, out, wt], 'bytes of input, output and weights', { ty: 'count', c: ['input', 'output', 'weights'] }] }, `h = ${c.h}. Two extra rows are read, because the kernel is 3 × 3.`);
    s('Does it fit twice?', 'need = 2I + 2O + K ≤ local memory', ['B', 'hw'], { need: [need, 'KB; tiles are held twice, one in work and one in transfer', { d: 1 }], ok: [ok, '1 if it fits', 'bool'] }, ok ? `${N1(need)} KB of ${hw[0]} KB` : `${N1(need)} KB do not fit into ${hw[0]} KB: this schedule is not possible`);
    s('Time to compute a tile', 't_c = @{h · W · 9 · C_{in} · C_{out}}{MAC/cycle}', ['sh', 'hw'], { 't_c': [tc, 'cycles', { ty: 'count' }] }, '');
    s('Time to move a tile', 't_d = @{I + O}{bytes/cycle}', ['B', 'hw'], { 't_d': [td, 'cycles', { ty: 'count' }] }, `${tc > td ? 'The arithmetic is the limit.' : 'The memory is the limit.'}`);
    s('Total with overlap', 't = tiles · max(t_c, t_d)', ['t_c', 't_d'], { tiles: [k, 'number of tiles', 'int32'], t: [tt, 'cycles for the layer', { ty: 'count' }] }, `${k} tiles;  rows read twice: ${2 * (k - 1)} of ${H}${ok ? '' : '. Not usable, because the tile does not fit'}`);
  }
});
})();
