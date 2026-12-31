/* walk-kd.js: knowledge distillation and low-rank adapters. Loaded by walk.js; the same file in every guide that uses it. */
(function () {
'use strict';
const WALK = typeof module !== 'undefined' && module.exports ? require('./walk.js') : window.WALK;
const { map, zip, flat, sum, mean, max, amax, mse, T, dot, mul, range, clip, rne, n, sg, list, norm, fq, sq, svd, softmax } = WALK.h, add = WALK.add;
const N1 = x => n(x, 1), N2 = x => n(x, 2), N3 = x => n(x, 3), N4 = x => n(x, 4), N5 = x => n(x, 5), sub = (A, B) => zip(A, B, (x, y) => x - y), plus = (A, B) => zip(A, B, (x, y) => x + y);
const KL = (p, q) => sum(p.map((v, i) => v > 0 ? v * Math.log(v / q[i]) : 0)), CL = ['cat', 'fox', 'dog', 'car'], TMP = v => ({ k: 'τ', label: 'Temperature τ', v, o: [[1, '1'], [2, '2'], [4, '4'], [8, '8']] });
const lab = { c: CL }, cos = (a, b) => dot(a, b) / (norm(a) * norm(b));

add('kdlogit', {
  t: 'Logit distillation: learn from the teacher’s doubts',
  task: 'A small image classifier learns from a large one. The label says only “cat”. The teacher also says that this cat looks rather like a fox and not at all like a car. A temperature makes these small probabilities visible.',
  ctl: [TMP(4), { k: 'α', label: 'Weight of the teacher α', v: 0.7, o: [[0, '0 (labels only)'], [0.5, '0.5'], [0.7, '0.7'], [1, '1 (teacher only)']] }],
  given: () => ({ 'z_t': [[6.2, 3.9, 2.8, -3.1], 'Teacher logits for one image.', { d: 1, ...lab }], 'z_s': [[2.1, 0.4, 1.9, 0.3], 'Student logits for the same image.', { d: 1, ...lab }], y: [[1, 0, 0, 0], 'Label, one-hot.', { ty: 'int32', fix: 1, ...lab }] }),
  run({ 'z_t': zt, 'z_s': zs, y }, c, s) {
    const t = c.τ, a = c.α, pt = softmax(zt.map(v => v / t)), ps = softmax(zs.map(v => v / t)), p1 = softmax(zs), ce = -Math.log(p1[y.indexOf(1)]), kl = KL(pt, ps), L = a * t * t * kl + (1 - a) * ce, g = zs.map((_, i) => a * t * (ps[i] - pt[i]) + (1 - a) * (p1[i] - y[i])), z2 = zs.map((v, i) => v - 0.5 * g[i]);
    s('Soften the teacher', 'p_t = softmax(@{z_t}{τ})', ['z_t'], { 'p_t': [pt, 'teacher probabilities at temperature τ', { d: 4, ...lab }] }, `τ = ${t}.  At τ = 1 they would be ${list(softmax(zt), 4)}`, (i, j) => `@{e^{${N1(zt[j])}/${t}}}{Σ} = ${N4(pt[j])}`);
    s('Soften the student in the same way', 'p_s = softmax(@{z_s}{τ})', ['z_s'], { 'p_s': [ps, 'student probabilities at temperature τ', { d: 4, ...lab }] }, '');
    s('Measure how far the student is from the teacher', 'KL = Σ_i p_{t,i} · ln @{p_{t,i}}{p_{s,i}}', ['p_t', 'p_s'], { KL: [kl, 'divergence between the two', { d: 5 }] }, `KL = ${N5(kl)}`);
    s('Add the ordinary loss on the label', 'CE = −ln softmax(z_s)_y', ['z_s', 'y'], { CE: [ce, 'cross-entropy at temperature 1', { d: 4 }] }, `−ln ${N4(p1[y.indexOf(1)])} = ${N4(ce)}`);
    s('Combine', 'L = α · τ^2 · KL + (1 − α) · CE', ['KL', 'CE'], { L: [L, 'loss of the student', { d: 4 }] }, `${a} · ${t * t} · ${N5(kl)} + ${N1(1 - a)} · ${N4(ce)} = ${N4(L)}.  The factor τ^2 keeps the gradient of the KL term at the same size for every τ.`);
    s('Gradient at the student’s logits', 'g = α · τ · (p_s − p_t) + (1 − α) · (softmax(z_s) − y)', ['p_s', 'p_t', 'z_s', 'y'], { g: [g, 'pushes up what the teacher finds likely', { d: 4, ...lab }] }, '', (i, j) => `${a} · ${t} · (${N3(ps[j])} − ${N3(pt[j])}) + ${N1(1 - a)} · (${N3(p1[j])} − ${y[j]}) = ${N4(g[j])}`);
    s('One step, as if the logits were the parameters', 'z_s ← z_s − η · g', ['z_s', 'g'], { 'z_s': [z2] }, `η = 0.5.  KL is now ${N5(KL(pt, softmax(z2.map(v => v / t))))}`);
  }
});

add('kdfeat', {
  t: 'Feature distillation and attention transfer: match what is inside',
  task: 'The student is also asked to look like the teacher in the middle of the network. FitNets projects the narrow student features to the teacher’s width. Attention transfer compares only where the features are strong.',
  given: () => ({ 'F_t': [[[1.2, 0.1, 0.8], [0.2, 0.0, 0.3], [2.1, 1.4, 1.7], [0.4, 0.3, 0.1]], 'Teacher features: 4 positions × 3 channels.', { d: 1 }], 'F_s': [[[0.6, 0.3], [0.5, 0.1], [0.9, 1.1], [0.1, 0.4]], 'Student features: the same 4 positions × 2 channels.', { d: 1 }], R: [[[0.8, 0.2, 0.6], [0.5, 0.9, 0.7]], 'Trainable regressor from 2 to 3 channels. It is thrown away after training.', { d: 1 }] }),
  run({ 'F_t': Ft, 'F_s': Fs, R }, c, s) {
    const P = mul(Fs, R), E = sub(P, Ft), L1 = mean(map(E, x => x * x)), qt = Ft.map(r => sum(r.map(x => x * x))), qs = Fs.map(r => sum(r.map(x => x * x))), at = qt.map(v => v / norm(qt)), as = qs.map(v => v / norm(qs)), L2 = norm(as.map((v, i) => v - at[i])), G = map(mul(T(Fs), E), x => 2 * x / 12);
    s('Project the student features', 'P = F_s R', ['F_s', 'R'], { P: [P, 'student features in the width of the teacher', { d: 2 }] }, '', (i, j) => `${Fs[i].map((v, k) => `(${N1(v)})(${N1(R[k][j])})`).join(' + ')} = ${N2(P[i][j])}`);
    s('Compare them with the teacher (FitNets)', 'E = P − F_t,   L_{hint} = mean(E^2)', ['P', 'F_t'], { E: [E, 'feature error', { d: 2 }], 'L_{hint}': [L1, 'hint loss', { d: 4 }] }, `L_{hint} = ${N4(L1)}`, (i, j) => `${N2(P[i][j])} − ${N1(Ft[i][j])} = ${N2(E[i][j])}`);
    s('Gradient for the regressor', 'G_R = @{∂L}{∂R} = @{2}{n} F_s^T E', ['F_s', 'E'], { 'G_R': [G, 'the gradient for F_s, which trains the student itself, is computed in the same way as (2/n) E R^T', { d: 4 }] }, '');
    s('Attention maps: strength at every position', 'A_t = @{Σ_c F_t^2}{‖Σ_c F_t^2‖},   A_s = @{Σ_c F_s^2}{‖Σ_c F_s^2‖}', ['F_t', 'F_s'], { 'A_t': [at, 'where the teacher looks'], 'A_s': [as, 'where the student looks'] }, 'No regressor is needed, because the channels are summed away.', { 'A_t': (i, j) => `@{${Ft[j].map(v => `${N1(v)}^2`).join(' + ')}}{${N3(norm(qt))}} = ${N3(at[j])}`, 'A_s': (i, j) => `@{${Fs[j].map(v => `${N1(v)}^2`).join(' + ')}}{${N3(norm(qs))}} = ${N3(as[j])}` });
    s('Compare the maps (attention transfer)', 'L_{AT} = ‖A_s − A_t‖_2', ['A_t', 'A_s'], { 'L_{AT}': [L2, 'attention-transfer loss', { d: 4 }] }, `L_{AT} = ${N4(L2)}`);
  }
});

add('kdrel', {
  t: 'Relational distillation: copy the distances, not the points',
  task: 'Teacher and student embed the same three images. Their spaces may differ in size and orientation, so single vectors cannot be compared. The pattern of distances and similarities can.',
  given: () => ({ 'E_t': [[[2.0, 0.5, 1.0], [1.8, 0.7, 1.1], [-1.0, 2.2, 0.3]], 'Teacher embeddings of three images: cat, fox, car.', { d: 1, r: ['cat', 'fox', 'car'] }], 'E_s': [[[0.4, 0.3], [0.1, 0.6], [-0.3, 0.2]], 'Student embeddings of the same images.', { d: 1, r: ['cat', 'fox', 'car'] }] }),
  run({ 'E_t': A, 'E_s': B }, c, s) {
    const nm = ['cat', 'fox', 'car'], D = E => E.map(a => E.map(b => norm(a.map((v, i) => v - b[i])))), avg = M => sum(M) / 6, dt = D(A), ds = D(B), nt = map(dt, v => v / avg(dt)), ns = map(ds, v => v / avg(ds)), hub = d => Math.abs(d) <= 1 ? d * d / 2 : Math.abs(d) - 0.5, L = sum(zip(ns, nt, (a, b) => hub(a - b))) / 6, S = E => E.map(a => E.map(b => cos(a, b))), o = { r: nm, c: nm };
    s('All pairwise distances', 'd_t = ‖E_t[i] − E_t[j]‖,   d_s = ‖E_s[i] − E_s[j]‖', ['E_t', 'E_s'], { 'd_t': [dt, 'distances in the teacher’s space', { d: 2, ...o }], 'd_s': [ds, 'distances in the student’s space', { d: 2, ...o }] }, '');
    s('Divide by the average distance', 'ψ_t = @{d_t}{mean(d_t)},   ψ_s = @{d_s}{mean(d_s)}', ['d_t', 'd_s'], { 'ψ_t': [nt, 'teacher pattern, free of scale', { d: 2, ...o }], 'ψ_s': [ns, 'student pattern', { d: 2, ...o }] }, `mean distances: ${N3(avg(dt))} and ${N3(avg(ds))}`, { 'ψ_s': (i, j) => `teacher ${N2(nt[i][j])}, student ${N2(ns[i][j])}` });
    s('Compare the patterns (RKD, distance)', 'L_D = mean Huber(ψ_s − ψ_t)', ['ψ_s', 'ψ_t'], { 'L_D': [L, 'distance loss', { d: 4 }] }, `For the teacher cat and fox are close (${N2(nt[0][1])}); the student has them at ${N2(ns[0][1])}.`);
    const f = (x, y) => softmax(y.map(v => cos(x, v) / 0.5)); const pt = S(A), ps = S(B);
    s('Cosine similarities, for a contrastive view', 'c_t = cos(E_t[i], E_t[j]),   c_s = cos(E_s[i], E_s[j])', ['E_t', 'E_s'], { 'c_t': [pt, 'teacher similarities', { d: 2, ...o }], 'c_s': [ps, 'student similarities', { d: 2, ...o }] }, 'CRD goes further: it trains the student so that its embedding of an image matches the teacher’s embedding of the same image better than that of any other.');
    s('Compare the similarities', 'L_S = mean((c_s − c_t)^2)', ['c_t', 'c_s'], { 'L_S': [mse(ps, pt), 'similarity loss', { d: 4 }] }, ''); void f;
  }
});

add('densekd', {
  t: 'Distillation for detectors and segmenters: one distribution for each channel',
  task: 'Most of an image is background, and a plain feature loss spends itself there. Channel-wise distillation (CWD) turns every channel into a distribution over positions, so that only the places where the channel fires count.',
  ctl: [TMP(4)],
  given: () => ({ 'F_t': [[[0.2, 6.1, 0.4, 0.1], [5.0, 0.3, 0.2, 0.6]], 'Teacher: 2 channels × 4 positions. Channel 1 fires on an object at position 2.', { d: 1 }], 'F_s': [[[0.8, 2.4, 1.9, 0.5], [2.2, 0.9, 1.4, 0.3]], 'Student features.', { d: 1 }] }),
  run({ 'F_t': A, 'F_s': B }, c, s) {
    const t = c.τ, P = A.map(r => softmax(r.map(v => v / t))), Q = B.map(r => softmax(r.map(v => v / t))), E = zip(P, Q, (p, q) => p * Math.log(p / q)), k = E.map(sum), L = t * t * mean(k);
    s('Teacher: softmax over the positions of each channel', 'p_{ci} = @{e^{F_{t,ci}/τ}}{Σ_j e^{F_{t,cj}/τ}}', ['F_t'], { p: [P, 'where each teacher channel is active'] }, `τ = ${t}`, (i, j) => `teacher value ${N1(A[i][j])} → ${N3(P[i][j])}`);
    s('Student: the same', 'q_{ci} = @{e^{F_{s,ci}/τ}}{Σ_j e^{F_{s,cj}/τ}}', ['F_s'], { q: [Q, 'where each student channel is active'] }, '');
    s('Divergence, position by position', 'k_{ci} = p_{ci} · ln @{p_{ci}}{q_{ci}}', ['p', 'q'], { k: [E, 'large where the teacher fires and the student does not', { d: 4 }] }, '', (i, j) => `${N3(P[i][j])} · ln @{${N3(P[i][j])}}{${N3(Q[i][j])}} = ${N4(E[i][j])}`);
    s('Average over the channels', 'L_{CWD} = @{τ^2}{C} Σ_c Σ_i k_{ci}', ['k'], { L: [L, 'distillation loss', { d: 4 }] }, `@{${t * t}}{2} · (${k.map(N4).join(' + ')}) = ${N4(L)}`);
    const m = sum(map(sub(B, A), x => x * x)); s('For comparison: the share of each position in a plain squared loss', 'w = @{(F_s − F_t)^2}{Σ (F_s − F_t)^2}', ['F_s', 'F_t'], { w: [map(sub(B, A), x => x * x / m), 'fraction of the squared error at each place', { d: 3 }] }, 'With thousands of background positions the many small errors there would add up. FGD handles this by separating foreground and background with masks.');
  }
});

add('selfkd', {
  t: 'Self-distillation: yesterday’s model teaches today’s',
  task: 'No bigger teacher is needed. A slowly moving average of the student gives steadier predictions than the student itself, and is used as the teacher.',
  ctl: [{ k: 'm', label: 'Momentum of the average', v: 0.9, o: [[0.5, '0.5'], [0.9, '0.9'], [0.99, '0.99']] }],
  given: () => ({ W: [[[0.9, -0.2], [0.1, 0.5], [-0.6, 0.4]], 'Student weights: 3 classes × 2 features.', { d: 1 }], 'W̄': [[[0.7, -0.1], [0.3, 0.3], [-0.5, 0.2]], 'Teacher weights: the running average of earlier students.', { d: 1 }], x: [[1.5, 0.8], 'Features of one image.', { d: 1 }], y: [[1, 0, 0], 'Label.', { ty: 'int32', fix: 1 }] }),
  run({ W, 'W̄': M, x, y }, c, s) {
    const pt = softmax(M.map(r => dot(r, x))), ps = softmax(W.map(r => dot(r, x))), tg = pt.map((p, i) => 0.5 * p + 0.5 * y[i]), L = -sum(tg.map((t, i) => t * Math.log(ps[i]))), G = ps.map((p, i) => x.map(v => (p - tg[i]) * v)), W2 = zip(W, G, (w, g) => w - 0.5 * g), M2 = zip(M, W2, (a, b) => c.m * a + (1 - c.m) * b);
    s('Ask the average model', 'p_t = softmax(W̄ x)', ['W̄', 'x'], { 'p_t': [pt, 'soft target; no gradient flows here'] }, '');
    s('Mix it with the label', 't = ½ p_t + ½ y', ['p_t', 'y'], { t: [tg, 'target of this step'] }, '', (i, j) => `½ · ${N3(pt[j])} + ½ · ${y[j]} = ${N3(tg[j])}`);
    s('Student forward pass and loss', 'p_s = softmax(W x),   L = −Σ t_i ln p_{s,i}', ['W', 'x', 't'], { 'p_s': [ps, 'student probabilities'], L: [L, 'loss', { d: 4 }] }, `L = ${N4(L)}`);
    s('Student step', 'W ← W − η (p_s − t) x^T', ['W', 'p_s', 't', 'x'], { W: [W2] }, 'η = 0.5', (i, j) => `${N1(W[i][j])} − 0.5 · (${N3(G[i][j])}) = ${N3(W2[i][j])}`);
    s('Let the teacher follow slowly', 'W̄ ← m · W̄ + (1 − m) · W', ['W̄', 'W'], { 'W̄': [M2] }, `m = ${c.m}`, (i, j) => `${c.m} · ${N1(M[i][j])} + ${N2(1 - c.m)} · ${N3(W2[i][j])} = ${N3(M2[i][j])}`);
  }
});

add('dml', {
  t: 'Mutual learning: two students teach each other',
  task: 'Two small networks train side by side. Each learns from the label and from the other’s current prediction. Neither has to be large.',
  given: () => ({ 'z_1': [[1.8, 0.6, 0.9, -0.5], 'Logits of student 1.', { d: 1, ...lab }], 'z_2': [[0.7, 1.5, 0.4, -0.9], 'Logits of student 2.', { d: 1, ...lab }], y: [[1, 0, 0, 0], 'Label.', { ty: 'int32', fix: 1, ...lab }] }),
  run({ 'z_1': a, 'z_2': b, y }, c, s) {
    const k = y.indexOf(1), p = softmax(a), q = softmax(b), L1 = -Math.log(p[k]) + KL(q, p), L2 = -Math.log(q[k]) + KL(p, q), g1 = p.map((v, i) => (v - y[i]) + (v - q[i])), g2 = q.map((v, i) => (v - y[i]) + (v - p[i])), a2 = a.map((v, i) => v - 0.5 * g1[i]), b2 = b.map((v, i) => v - 0.5 * g2[i]);
    s('Both predict', 'p = softmax(z_1),   q = softmax(z_2)', ['z_1', 'z_2'], { p: [p, 'prediction of student 1', lab], q: [q, 'prediction of student 2', lab] }, '');
    s('Loss of student 1', 'L_1 = −ln p_y + KL(q ‖ p)', ['p', 'q', 'y'], { 'L_1': [L1, 'label loss plus distance from the partner', { d: 4 }] }, `${N4(-Math.log(p[k]))} + ${N4(KL(q, p))} = ${N4(L1)}`);
    s('Loss of student 2', 'L_2 = −ln q_y + KL(p ‖ q)', ['p', 'q', 'y'], { 'L_2': [L2, 'the same with the roles swapped', { d: 4 }] }, `${N4(-Math.log(q[k]))} + ${N4(KL(p, q))} = ${N4(L2)}`);
    s('Gradients', 'g_1 = (p − y) + (p − q),   g_2 = (q − y) + (q − p)', ['p', 'q', 'y'], { 'g_1': [g1, 'gradient at the logits of student 1', lab], 'g_2': [g2, 'gradient at the logits of student 2', lab] }, 'The partner’s prediction is treated as a constant.');
    s('Both take a step', 'z_1 ← z_1 − η · g_1,   z_2 ← z_2 − η · g_2', ['z_1', 'z_2', 'g_1', 'g_2'], { 'z_1': [a2], 'z_2': [b2] }, `probability of the right class: ${N3(p[k])} → ${N3(softmax(a2)[k])} and ${N3(q[k])} → ${N3(softmax(b2)[k])}`);
  }
});

add('dfkd', {
  t: 'Data-free distillation: the teacher dreams up its own examples',
  task: 'The training images are gone, only the teacher is left. An input is changed until the teacher is sure of a class and its BatchNorm statistics look natural. The student is then trained on such inputs.',
  ctl: [{ k: 'it', label: 'Steps on the input', v: 60, o: [[1, '1'], [20, '20'], [60, '60']] }],
  given: () => ({ x: [[0.1, -0.3, 0.2], 'Random start.', { d: 1 }], 'W_t': [[[1.2, -0.4, 0.3], [-0.7, 0.9, 0.2], [0.1, -0.5, 1.1]], 'Teacher classifier: 3 classes × 3 features.', { d: 1 }], m: [[0.5, 0.1, 0.0], 'Stored BatchNorm mean of the features.', { d: 1 }], 'W_s': [[[0.4, 0.1, 0.0], [0.0, 0.3, 0.1], [0.2, 0.0, 0.2]], 'Student classifier.', { d: 1 }] }),
  run({ x, 'W_t': A, m, 'W_s': B }, c, s) {
    const y = 0, p = u => softmax(A.map(r => dot(r, u))), L = u => -Math.log(p(u)[y]) + 0.5 * sum(u.map((v, i) => (v - m[i]) ** 2)), g = u => { const q = p(u), d = q.map((v, i) => v - (i === y ? 1 : 0)); return u.map((v, j) => dot(d, A.map(r => r[j])) + (v - m[j])); }, G = g(x), x1 = x.map((v, i) => v - 0.3 * G[i]); let u = x1; for (let i = 1; i < c.it; i++) { const k = g(u); u = u.map((v, j) => v - 0.3 * k[j]); }
    const pt = p(u), ps = softmax(B.map(r => dot(r, u))), B2 = zip(B, ps.map((v, i) => u.map(w => (v - pt[i]) * w)), (a, b) => a - 0.5 * b);
    s('Choose a class and ask the teacher', 'p_t = softmax(W_t x)', ['W_t', 'x'], { 'p_t': [p(x), 'teacher prediction for the noise'] }, `wanted: class 1, now at ${N3(p(x)[y])}`);
    s('Write the loss of the image', 'L = −ln p_{t,1} + ½ ‖x − m‖^2', ['p_t', 'x', 'm'], { L: [L(x), 'low if the teacher is sure and the features are typical', { d: 4 }] }, `L = ${N4(L(x))}`);
    s('Change the input, not the weights', 'g = W_t^T (p_t − [1, 0, 0]) + (x − m),   x ← x − η · g', ['x', 'W_t', 'm'], { g: [G, 'gradient for the input'], x: [x1] }, '', { x: (i, j) => `${N1(x[j])} − 0.3 · (${N3(G[j])}) = ${N3(x1[j])}` });
    s('Repeat', 'x ← x − η · @{∂L}{∂x}', ['x'], { x: [u], 'p_t': [pt], L: [L(u)] }, `${c.it} step${c.it > 1 ? 's' : ''}: the teacher gives class 1 a probability of ${N3(pt[y])}`);
    s('Train the student on the synthetic input', 'p_s = softmax(W_s x),   W_s ← W_s − η (p_s − p_t) x^T', ['x', 'p_t', 'W_s'], { 'p_s': [ps, 'student prediction'], 'W_s': [B2] }, `KL ${N4(KL(pt, ps))} before the step, ${N4(KL(pt, softmax(B2.map(r => dot(r, u)))))} after`);
  }
});

add('seqkd', {
  t: 'Distilling language models: whose text is graded?',
  task: 'At each position teacher and student give a distribution over the next word. Forward KL makes the student cover everything the teacher might say; reverse KL makes it avoid what the teacher would not. On-policy methods grade text that the student wrote.',
  ctl: [{ k: 'm', label: 'Text comes from', v: 'on', o: [['off', 'The teacher (sequence-level)'], ['on', 'The student (on-policy)']] }],
  given: () => ({ 'P_t': [[[0.70, 0.25, 0.04, 0.01], [0.10, 0.05, 0.80, 0.05], [0.45, 0.45, 0.05, 0.05]], 'Teacher probabilities: 3 positions × 4 words.', { d: 2, c: ['the', 'a', 'cat', 'xq'], fix: 1 }], 'P_s': [[[0.40, 0.30, 0.10, 0.20], [0.20, 0.10, 0.50, 0.20], [0.70, 0.10, 0.10, 0.10]], 'Student probabilities for the same positions.', { d: 2, c: ['the', 'a', 'cat', 'xq'], fix: 1 }] }),
  run({ 'P_t': P, 'P_s': Q }, c, s) {
    const V = ['the', 'a', 'cat', 'xq'], src = c.m === 'on' ? Q : P, w = src.map(r => r.indexOf(Math.max(...r))), fw = zip(P, Q, (p, q) => p * Math.log(p / q)), rv = zip(Q, P, (q, p) => q * Math.log(q / p)), L = c.m === 'on' ? rv : fw;
    s('Write a text', c.m === 'on' ? 'y = argmax P_s' : 'y = argmax P_t', [c.m === 'on' ? 'P_s' : 'P_t'], { y: [w.map(i => V[i]), 'the text on which both models are compared; here the most likely word is taken', { ty: 'token' }] }, c.m === 'on' ? 'The student is graded on its own habits, including its mistakes.' : 'The student sees only text that the teacher would write.');
    s('Forward KL, word by word', 'f = P_t · ln @{P_t}{P_s}', ['P_t', 'P_s'], { f: [fw, 'large where the teacher expects a word that the student neglects', { d: 3, c: V }] }, `sum for each position: ${list(fw.map(sum))}`, (i, j) => `${N2(P[i][j])} · ln @{${N2(P[i][j])}}{${N2(Q[i][j])}} = ${N3(fw[i][j])}`);
    s('Reverse KL, word by word', 'r = P_s · ln @{P_s}{P_t}', ['P_t', 'P_s'], { r: [rv, 'large where the student spends probability that the teacher does not', { d: 3, c: V }] }, `sum for each position: ${list(rv.map(sum))}. Look at the nonsense word xq.`, (i, j) => `${N2(Q[i][j])} · ln @{${N2(Q[i][j])}}{${N2(P[i][j])}} = ${N3(rv[i][j])}`);
    s('Average over the text', c.m === 'on' ? 'L = @{1}{K} Σ_k KL(P_s ‖ P_t)' : 'L = @{1}{K} Σ_k KL(P_t ‖ P_s)', [c.m === 'on' ? 'r' : 'f'], { L: [mean(L.map(sum)), 'loss of the student', { d: 4 }] }, `(${L.map(sum).map(N3).join(' + ')}) / 3 = ${N4(mean(L.map(sum)))}`);
    const G = map(P, (p, i, j) => c.m === 'on' ? Q[i][j] * (Math.log(Q[i][j] / p) - sum(rv[i])) : Q[i][j] - p);
    s('Gradient at the student’s logits', c.m === 'on' ? 'g = P_s · (ln @{P_s}{P_t} − KL)' : 'g = P_s − P_t', ['P_s', 'P_t'], { g: [G, 'a positive number means: lower this logit', { d: 3, c: V }] }, 'Averaged over the positions in training.');
  }
});

add('stepkd', {
  t: 'Step distillation: two teacher steps in one',
  task: 'A diffusion model removes noise in many small steps. In progressive distillation the student learns to land in one step where the teacher lands in two. Consistency models ask for the same end point from every place on the path.',
  given: () => ({ x: [[1.4, -0.9, 0.6], 'Noisy sample at time t = 1.', { d: 1 }], μ: [[0.5, 0.2, -0.3], 'Centre of the data in this toy model: data are normal around μ.', { d: 1 }] }),
  run({ x, μ: mu }, c, s) {
    const sd = 0.4, x0 = (x, t) => x.map((v, i) => { const a = 1 - t, k = a * sd * sd / (a * a * sd * sd + t * t); return mu[i] + k * (v - a * mu[i]); }), step = (x, t, u) => { const d = x0(x, t); return x.map((v, i) => { const e = (v - (1 - t) * d[i]) / t; return (1 - u) * d[i] + u * e; }); }, d1 = x0(x, 1), x5 = step(x, 1, .5), d2 = x0(x5, .5), x25 = step(x5, .5, .25), tg = (() => { const t = 1, u = .25; return x25.map((v, i) => (v - (u / t) * x[i]) / ((1 - u) - (u / t) * (1 - t))); })(), one = x.map((v, i) => .75 * d1[i] + .25 * v), E = one.map((v, i) => v - x25[i]);
    s('Teacher step 1: guess the clean image', 'd_1 = D(x, 1)', ['x', 'μ'], { 'd_1': [d1, 'the teacher’s best guess from pure noise: the mean of the data'] }, 'Path: x_t = (1 − t) · clean + t · noise');
    s('Move to t = 0.5', 'x_{0.5} = 0.5 · d_1 + 0.5 · noise,   noise = @{x − (1 − t) d}{t}', ['x', 'd_1'], { 'x_{0.5}': [x5, 'sample after the first teacher step'] }, '', (i, j) => `0.5 · ${N3(d1[j])} + 0.5 · (${N3(x[j])}) = ${N3(x5[j])}`);
    s('Teacher step 2: guess again and move to t = 0.25', 'd_2 = D(x_{0.5}, 0.5)', ['x_{0.5}', 'μ'], { 'd_2': [d2, 'a sharper guess, because some noise is gone'], 'x_{0.25}': [x25, 'where two teacher steps end'] }, '');
    s('What one long step of the teacher would give', "x' = 0.75 · d_1 + 0.25 · x,   e = x' − x_{0.25}", ['d_1', 'x'], { "x'": [one, 'a single step of the same length'], e: [E, 'the error of skipping the middle'] }, `length of the error: ${N4(norm(E))}`);
    s('Turn the end point into a target for the student', 'd* such that 0.75 · d* + 0.25 · noise = x_{0.25}', ['x_{0.25}', 'x'], { 'd*': [tg, 'clean guess that makes one student step equal to two teacher steps'] }, '', (i, j) => `@{${N3(x25[j])} − 0.25 · (${N3(x[j])})}{0.75} = ${N3(tg[j])}`);
    s('Train the student', 'L = ‖D_s(x, 1) − d*‖^2', ['d*', 'd_1'], { L: [sum(d1.map((v, i) => (v - tg[i]) ** 2)), 'loss if the student starts as a copy of the teacher', { d: 5 }] }, 'Then the student becomes the teacher, and the number of steps is halved again. DMD2 instead matches the distribution of the results.');
  }
});

add('qad', {
  t: 'Quantization-aware distillation: the float model teaches its quantized copy',
  task: 'The student is the teacher with fake-quantized weights. The loss compares their outputs, so no labels are needed, and the straight-through gradient updates the float copy behind the student.',
  ctl: [{ k: 'b', label: 'Bits', v: 2, o: [[4, '4 bits'], [3, '3 bits'], [2, '2 bits']] }, { k: 'it', label: 'Steps', v: 100, o: [[1, '1'], [20, '20'], [100, '100']] }],
  given: () => ({ W: [[[1.4, -0.5, 0.6], [-0.8, 0.9, 0.3], [0.2, -0.7, 1.1]], 'Weights of the float model: 3 classes × 3 features.', { d: 1 }], X: [[[1.0, 0.4, -0.6], [-0.3, 1.2, 0.5], [0.2, -0.9, 1.4]], 'Three unlabelled inputs.', { d: 1 }] }),
  run({ W, X }, c, s) {
    const m = 2 ** (c.b - 1) - 1, S = amax(W) / m, Q = V => fq(V, S, c.b), P = D => X.map(x => softmax(D.map(r => dot(r, x)))), Pt = P(W), K = D => mean(P(D).map((q, i) => KL(Pt[i], q))), g = V => { const E = sub(P(Q(V)), Pt); return map(mul(T(E), X), v => v / 3); }, G = g(W); let V = W, b = { L: K(Q(W)), V: W }; for (let t = 0; t < c.it; t++) { V = zip(V, g(V), (v, u) => v - 0.3 * u); const l = K(Q(V)); if (l < b.L) b = { L: l, V }; }
    const q0 = sq(W, S, c.b), q1 = sq(b.V, S, c.b);
    s('Teacher predictions', 'P_t = softmax(X W^T)', ['X', 'W'], { 'P_t': [Pt, 'soft targets, one row for each input'] }, '');
    s('Quantize a copy', 'V = W,   s = @{max|V|}{q_{max}},   Ŵ = s · clip(round(@{V}{s}))', ['W'], { V: [W, 'float copy that will be trained'], s: [S, 'step size', { d: 4 }], 'Ŵ': [Q(W), 'weights of the student'] }, `s = ${N4(S)}`, { 'Ŵ': (i, j) => `${N4(S)} · round(${N3(W[i][j] / S)}) = ${N3(Q(W)[i][j])}` });
    s('Student predictions and loss', 'P_s = softmax(X Ŵ^T),   L = mean KL(P_t ‖ P_s)', ['X', 'Ŵ', 'P_t'], { 'P_s': [P(Q(W)), 'student probabilities'], L: [K(Q(W)), 'distance from the teacher', { d: 5 }] }, `L = ${N5(K(Q(W)))}`);
    s('Gradient, straight through the rounding', 'G = @{1}{N} (P_s − P_t)^T X', ['P_s', 'P_t', 'X'], { G: [G, 'gradient for the float copy'] }, '');
    s('Update, and repeat', 'V ← V − η · G,   q = clip(round(@{V}{s}))', ['V', 'G', 's'], { V: [b.V], q: [q1, 'integers of the student; framed ones differ from plain rounding', { ty: 'int' + c.b, hl: (i, j) => q1[i][j] !== q0[i][j] }], L: [b.L] }, `best of ${c.it} step${c.it > 1 ? 's' : ''}: L = ${N5(b.L)}, against ${N5(K(Q(W)))} for post-training rounding`);
  }
});

/* ------------------------------------------------------------------ adapters */
add('lora', {
  t: 'LoRA: train a thin correction beside a frozen weight',
  task: 'The large weight W stays as it is. Two thin matrices A and B learn a correction of low rank. B starts at zero, so training begins exactly at the original model.',
  ctl: [{ k: 'r', label: 'Rank r', v: 1, data: 1, o: [[1, '1'], [2, '2']] }, { k: 'α', label: 'α', v: 2, o: [[1, '1'], [2, '2'], [4, '4']] }],
  given: c => ({ W: [[[0.8, -0.3, 0.5, 0.1], [0.2, 0.6, -0.4, 0.3], [-0.5, 0.1, 0.7, -0.2]], 'Frozen weight: 3 outputs × 4 inputs.', { d: 1 }], A: [[[0.3, -0.2, 0.1, 0.4], [0.1, 0.5, -0.3, 0.2]].slice(0, c.r), 'Small random matrix: r × 4.', { d: 1 }], B: [range(3).map(() => range(c.r).map(() => 0)), 'Zero matrix: 3 × r.', { d: 2 }], x: [[1.0, -0.5, 0.8, 0.3], 'One input.', { d: 1 }], t: [[1.0, 0.0, 0.5], 'Wanted output for the new task.', { d: 1 }] }),
  run({ W, A, B, x, t }, c, s) {
    const k = c.α / c.r, f = (A, B) => W.map((r, i) => dot(r, x) + k * dot(B[i], A.map(a => dot(a, x)))), h = A.map(a => dot(a, x)), y = f(A, B), e = y.map((v, i) => v - t[i]), gB = e.map(v => h.map(u => k * v * u)), gA = A.map((_, r) => x.map(v => k * dot(e, B.map(b => b[r])) * v)); let a = A, b = B; const st = (a, b) => { const h = a.map(q => dot(q, x)), e = f(a, b).map((v, i) => v - t[i]); return [map(a, (v, r, j) => v - 0.3 * k * dot(e, b.map(q => q[r])) * x[j]), map(b, (v, i, r) => v - 0.3 * k * e[i] * h[r])]; };
    const [a1, b1] = st(a, b); [a, b] = [a1, b1]; for (let i = 0; i < 60; i++)[a, b] = st(a, b); const D = map(mul(b, a), v => k * v);
    s('Forward pass through both paths', 'h = A x,   y = W x + @{α}{r} B h', ['W', 'A', 'B', 'x'], { h: [h, 'the input squeezed to r numbers'], y: [y, 'output; with B = 0 it equals W x'] }, `α / r = ${k}`, { y: (i, j) => `${W[j].map((w, q) => `(${N1(w)})(${N1(x[q])})`).join(' + ')} + 0 = ${N3(y[j])}` });
    s('Loss', 'e = y − t,   L = ½ ‖e‖^2', ['y', 't'], { e: [e, 'output error'], L: [sum(e.map(v => v * v)) / 2, 'loss', { d: 4 }] }, '');
    s('Gradients, for A and B only', 'G_B = @{α}{r} e h^T,   G_A = @{α}{r} B^T e x^T', ['e', 'h', 'B', 'x'], { 'G_B': [gB, 'gradient of B'], 'G_A': [gA, 'gradient of A; zero in the first step, because B is zero'] }, 'W receives no gradient and needs no optimizer state.', { 'G_B': (i, j) => `${k} · (${N3(e[i])}) · (${N3(h[j])}) = ${N3(gB[i][j])}` });
    s('Update', 'B ← B − η G_B,   A ← A − η G_A', ['A', 'B', 'G_A', 'G_B'], { B: [b1], A: [a1] }, 'η = 0.3');
    s('Repeat', '60 more steps', ['A', 'B'], { B: [b], A: [a], L: [sum(f(a, b).map((v, i) => (v - t[i]) ** 2)) / 2] }, `output now ${list(f(a, b))}`);
    s('Merge for inference', 'Δ = @{α}{r} · B A,   W_{new} = W + Δ', ['W', 'A', 'B'], { Δ: [D, `the correction, a matrix of rank ${c.r}`], 'W_{new}': [plus(W, D), 'one ordinary weight; the adapter costs nothing any more'] }, `trained numbers: ${c.r} · (3 + 4) = ${c.r * 7}, against 12 in W. For a 4,096 × 4,096 layer with r = 16 it is 131,072 against 16.8 million.`, (i, j) => `${k} · (${b[i].map((v, q) => `(${N3(v)})(${N3(a[q][j])})`).join(' + ')}) = ${N3(D[i][j])}`);
  }
});

const NF4 = [-1, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.723, 1];
const nf = (r) => { const a = amax(r) || 1, q = r.map(v => NF4.reduce((b, l, i) => Math.abs(l - v / a) < Math.abs(NF4[b] - v / a) ? i : b, 0)); return { a, q, d: q.map(i => a * NF4[i]) }; };
add('qlora', {
  t: 'QLoRA: a 4-bit base with a float adapter',
  task: 'The frozen weight is stored in NF4, a table of 16 values placed where a normal distribution has its quantiles. In the forward pass it is decoded to BF16 and the LoRA path is added.',
  given: () => ({ W: [[[0.12, -0.31, 0.05, 0.62], [-0.08, 0.21, -0.45, 0.02]], 'Weights of the base model: two blocks of four (64 in the real format).', { d: 2 }], x: [[0.7, -1.1, 0.4, 0.9], 'One input.', { d: 1 }], A: [[[0.2, -0.1, 0.3, 0.1]], 'LoRA matrix, rank 1.', { ty: 'bf16', d: 1 }], B: [[[0.4], [-0.3]], 'LoRA matrix after some training.', { ty: 'bf16', d: 1 }] }),
  run({ W, x, A, B }, c, s) {
    const f = W.map(nf), a = f.map(o => o.a), Q = f.map(o => o.q), D = f.map(o => o.d), h = dot(A[0], x), y = D.map(r => dot(r, x)), z = B.map(b => b[0] * h), u = W.map(r => fq([r], amax(r) / 7, 4)[0]);
    s('Scale each block to −1 … 1', 'a_g = max|W_g|,   V = @{W}{a_g}', ['W'], { a: [a, 'one scale for each block', { d: 2 }], V: [W.map((r, i) => r.map(v => v / a[i])), 'normalised weights'] }, '');
    s('Look up the nearest NF4 value', 'q = argmin_i |NF4_i − V|', ['V'], { NF4: [NF4, 'the 16 levels: dense near 0, sparse at the ends', { d: 4 }], q: [Q, 'stored 4-bit indices', 'uint4'] }, '', { q: (i, j) => `${N3(W[i][j] / a[i])} is closest to ${N4(NF4[Q[i][j]])}, which is entry → ${Q[i][j]}` });
    s('Decode', 'Ŵ = a_g · NF4_q', ['q', 'a', 'NF4'], { 'Ŵ': [D, 'weights as the forward pass sees them', { ty: 'bf16', d: 4 }] }, `MSE ${n(mse(D, W), 6)};  a uniform 4-bit grid gives ${n(mse(u, W), 6)}`, (i, j) => `${N2(a[i])} · ${N4(NF4[Q[i][j]])} = ${N4(D[i][j])}`);
    s('Double quantization', '256 block scales share one FP32 scale and are stored in 8 bits', ['a'], { bits: [[4 + 32 / 64, 4 + 8 / 64 + 32 / (64 * 256)], 'bits per weight with FP32 scales, and with quantized scales', { d: 3, c: ['plain', 'double'] }] }, '4 + 32/64 = 4.5  and  4 + 8/64 + 32/(64 · 256) = 4.127');
    s('Forward pass', 'y_0 = Ŵ x,   y_a = B A x,   y = y_0 + y_a', ['Ŵ', 'x', 'A', 'B'], { 'y_0': [y, 'output of the frozen base'], 'y_a': [z, 'output of the adapter', { d: 4 }], y: [y.map((v, i) => v + z[i]), 'sum'] }, `A x = ${N3(h)}`, { y: (i, j) => `${N3(y[j])} ${sg(z[j], 3)} = ${N3(y[j] + z[j])}` });
    s('Backward pass', 'gradients pass through Ŵ to earlier layers; only A and B are updated', ['Ŵ', 'y'], { trained: [[0, 1, 1], '1 for tensors that change in training', { ty: 'bool', c: ['Ŵ', 'A', 'B'] }] }, 'The adapter also learns to repair a part of the quantization error.');
  }
});

add('dora', {
  t: 'DoRA: train direction and length apart',
  task: 'Every column of the weight is split into its length and its direction. LoRA changes the direction, and a separate vector changes the length.',
  given: () => ({ W: [[[0.6, -0.8, 0.3], [0.8, 0.6, -0.4]], 'Frozen weight: 2 outputs × 3 inputs.', { d: 1 }], A: [[[0.2, -0.3, 0.5]], 'LoRA matrix, rank 1.', { d: 1 }], B: [[[0.4], [-0.1]], 'LoRA matrix after a few steps.', { d: 1 }], g: [[0.1, -0.2, 0.05], 'Gradient of the lengths in this step.', { d: 2 }] }),
  run({ W, A, B, g }, c, s) {
    const cn = M => T(M).map(norm), m = cn(W), V = plus(W, mul(B, A)), v = cn(V), D = V.map(r => r.map((x, j) => x / v[j])), m2 = m.map((x, j) => x - 0.5 * g[j]), W2 = D.map(r => r.map((x, j) => x * m2[j]));
    s('Length of every column', 'm_j = ‖W_{:j}‖', ['W'], { m: [m, 'trainable lengths, started from the original weight'] }, '', (i, j) => `√(${T(W)[j].map(v => `${N1(v)}^2`).join(' + ')}) = ${N3(m[j])}`);
    s('Add the LoRA correction', 'V = W + B A', ['W', 'A', 'B'], { V: [V, 'weight with changed direction'] }, '', (i, j) => `${N1(W[i][j])} + (${N1(B[i][0])})(${N1(A[0][j])}) = ${N3(V[i][j])}`);
    s('Keep only the direction', 'D_{:j} = @{V_{:j}}{‖V_{:j}‖}', ['V'], { D: [D, 'columns of length 1'] }, `lengths of V: ${list(v)}`);
    s('Update the lengths', 'm ← m − η · g', ['m', 'g'], { m: [m2] }, 'η = 0.5');
    s('Put them together', "W' = m_j · D_{:j}", ['m', 'D'], { "W'": [W2, 'weight in use; it can be merged like LoRA'] }, `extra trainable numbers compared with LoRA: ${m.length}`, (i, j) => `${N3(m2[j])} · ${N3(D[i][j])} = ${N3(W2[i][j])}`);
  }
});

add('adalora', {
  t: 'AdaLoRA: give rank to the layers that need it',
  task: 'The adapter is written like a singular value decomposition, P · diag(λ) · Q. During training the least important λ of all layers are set to zero, until a total budget of ranks is met.',
  ctl: [{ k: 'K', label: 'Total rank budget', v: 5, o: [[3, '3'], [5, '5'], [7, '7']] }],
  given: () => ({ λ: [[[0.9, 0.35, 0.08], [0.25, 0.12, 0.05], [0.7, 0.6, 0.4]], 'Singular values of three layers, rank 3 each.', { d: 2, r: ['layer 1', 'layer 2', 'layer 3'] }], g: [[[0.2, 0.5, 0.1], [0.3, 0.2, 0.9], [0.4, 0.1, 0.6]], 'Running mean of |λ · gradient| of each singular direction, from its vectors.', { d: 1 }] }),
  run({ λ: l, g }, c, s) {
    const S = zip(l, g, (a, b) => Math.abs(a) * b), so = flat(S).slice().sort((a, b) => b - a), th = so[c.K - 1], M = map(S, v => v >= th - 1e-12 ? 1 : 0), rk = M.map(sum), nm = ['layer 1', 'layer 2', 'layer 3'];
    s('Score every singular direction', 'S = |λ| · g', ['λ', 'g'], { S: [S, 'how much the loss depends on this direction', { d: 3, r: nm }] }, '', (i, j) => `${N2(l[i][j])} · ${N1(g[i][j])} = ${N3(S[i][j])}`);
    s('Rank all layers together', 'θ = K-th largest score', ['S'], { θ: [th, 'threshold'] }, `K = ${c.K}: ${so.map(N3).join(', ')}`);
    s('Mask the rest', 'M = [S ≥ θ],   λ ← λ ⊙ M', ['S', 'θ', 'λ'], { M: [M, '1 for directions that stay', { ty: 'bool', r: nm }], λ: [zip(l, M, (a, b) => a * b)] }, 'A masked value may come back while the budget is still being lowered.');
    s('Count the ranks', 'r_l = Σ_k M_{lk}', ['M'], { r: [rk, 'rank of each layer', { ty: 'int32', c: nm }] }, `${rk.join(' + ')} = ${sum(rk)}. Equal ranks would be ${N1(c.K / 3)} each.`);
  }
});

add('loraplus', {
  t: 'LoRA+: a faster learning rate for B',
  task: 'With one learning rate for both matrices, B learns too slowly. LoRA+ gives B a rate that is λ times larger. The rest of LoRA stays the same.',
  ctl: [{ k: 'ρ', label: 'Ratio λ = η_B / η_A', v: 16, o: [[1, '1 (LoRA)'], [4, '4'], [16, '16']].map(o => o) }],
  given: () => ({ A: [[[0.3, -0.2, 0.4]], 'LoRA matrix A, rank 1.', { d: 1 }], B: [[[0], [0]], 'LoRA matrix B.', { d: 1 }], X: [[[1, 0.2, -0.5], [0.3, 1.1, 0.4], [-0.6, 0.5, 0.9]], 'Three inputs.', { d: 1 }], R: [[[0.6, -0.3], [-0.2, 0.1], [0.4, -0.2]], 'Correction that the adapter should produce for each input.', { d: 1 }] }),
  run({ A, B, X, R }, c, s) {
    const eta = 0.05, L = (A, B) => mse(mul(mul(X, T(A)), T(B)), R), gr = (A, B) => { const H = mul(X, T(A)), E = map(sub(mul(H, T(B)), R), v => v / 3); return [mul(T(mul(E, B)), X), mul(T(E), H)]; }, adam = (rho, N) => { let a = A, b = B, ma = map(A, () => 0), va = ma, mb = map(B, () => 0), vb = mb; const h = [L(a, b)]; for (let t = 1; t <= N; t++) { const [ga, gb] = gr(a, b), up = (p, m, v, lr) => zip(p, zip(m, v, (x, y) => (x / (1 - 0.9 ** t)) / (Math.sqrt(y / (1 - 0.999 ** t)) + 1e-8)), (x, d) => x - lr * d); ma = zip(ma, ga, (x, g) => .9 * x + .1 * g); va = zip(va, ga, (x, g) => .999 * x + .001 * g * g); mb = zip(mb, gb, (x, g) => .9 * x + .1 * g); vb = zip(vb, gb, (x, g) => .999 * x + .001 * g * g); a = up(a, ma, va, eta / 4); b = up(b, mb, vb, eta / 4 * rho); h.push(L(a, b)); } return { a, b, h }; };
    const [ga, gb] = gr(A, B), one = adam(c.ρ, 1), P = adam(c.ρ, 12), Q = adam(1, 12), cc = range(5).map(i => 'step ' + i * 3);
    s('Gradients at the start', 'G_A = B^T E^T X,   G_B = E^T X A^T', ['A', 'B', 'X', 'R'], { 'G_A': [ga, 'zero, because B is zero'], 'G_B': [gb, 'the only gradient that is not zero'] }, 'E is the output error, averaged over the inputs.');
    s('Two learning rates', 'η_B = λ · η_A', [], { η: [[eta / 4, eta / 4 * c.ρ], 'rates of A and B', { d: 4, c: ['A', 'B'] }] }, `λ = ${c.ρ}`);
    s('First Adam step', 'A ← A − η_A · Adam(G_A),   B ← B − η_B · Adam(G_B)', ['A', 'B', 'G_A', 'G_B', 'η'], { A: [one.a], B: [one.b, null, { d: 4 }] }, 'Adam makes every step about as long as its learning rate, so the ratio decides how fast B leaves zero.');
    s('Follow the loss', 'L_{λ} = mean((X A^T B^T − R)^2)  along the training', ['X', 'R'], { 'L_{λ}': [range(5).map(i => P.h[i * 3]), 'loss with this ratio', { d: 4, c: cc }], 'L_1': [range(5).map(i => Q.h[i * 3]), 'loss with equal rates', { d: 4, c: cc }] }, `after 12 steps: ${N4(P.h[12])} against ${N4(Q.h[12])}`);
  }
});

add('loftq', {
  t: 'LoftQ and PiSSA: start the adapter with something useful',
  task: 'QLoRA starts with B = 0, so the model begins with the full quantization error. LoftQ puts the largest part of that error into the adapter from the start. PiSSA starts the adapter with the main directions of the weight itself.',
  ctl: [{ k: 'b', label: 'Bits of the base', v: 2, o: [[4, '4 bits'], [3, '3 bits'], [2, '2 bits']] }, { k: 'it', label: 'Alternations', v: 5, o: [[1, '1'], [2, '2'], [5, '5']] }],
  given: () => ({ W: [[[0.9, -0.4, 0.3, 0.7], [0.5, -0.1, 0.4, 0.2], [-0.8, 0.5, -0.1, -0.6]], 'Weight to quantize: 3 × 4.', { d: 1 }] }),
  run({ W }, c, s) {
    const q = M => fq(M, amax(M) / (2 ** (c.b - 1) - 1), c.b), lr = M => { const t = svd(M, 1)[0]; return { s: t.s, B: t.u.map(v => [v * Math.sqrt(t.s)]), A: [t.v.map(v => v * Math.sqrt(t.s))] }; }; const Q0 = q(W), R0 = sub(W, Q0), f = lr(R0); let Q = Q0, L = f, best = { e: Math.sqrt(mse(plus(Q0, mul(f.B, f.A)), W)), Q: Q0, L: f };
    for (let i = 1; i < c.it; i++) { Q = q(sub(W, mul(L.B, L.A))); L = lr(sub(W, Q)); const e = Math.sqrt(mse(plus(Q, mul(L.B, L.A)), W)); if (e < best.e) best = { e, Q, L }; }
    s('Quantize the weight', 'Q = quant(W)', ['W'], { Q: [Q0, 'low-bit base'] }, `error without adapter: ${N4(Math.sqrt(mse(Q0, W)))} (root mean square)`);
    s('Look at what is missing', 'R = W − Q', ['W', 'Q'], { R: [R0, 'quantization error'] }, '', (i, j) => `${N1(W[i][j])} − (${N3(Q0[i][j])}) = ${N3(R0[i][j])}`);
    s('Take its strongest direction', 'σ, u, v = first singular values and vectors of R,   B = u · √σ,   A = √σ · v^T', ['R'], { B: [f.B, 'left factor, rank 1'], A: [f.A, 'right factor'], σ: [f.s, 'largest singular value of R'] }, `σ^2 = ${N4(f.s ** 2)} of ‖R‖^2 = ${N4(sum(map(R0, x => x * x)))}`);
    s('Alternate', 'Q = quant(W − B A),   then B, A from the SVD of W − Q', ['W', 'A', 'B'], { Q: [best.Q], B: [best.L.B], A: [best.L.A] }, `best of ${c.it} round${c.it > 1 ? 's' : ''}`);
    s('Compare the starting points', '‖Q + B A − W‖', ['Q', 'A', 'B', 'W'], { errors: [[Math.sqrt(mse(Q0, W)), best.e], 'distance of the first training step from the original model', { d: 4, c: ['QLoRA (B = 0)', 'LoftQ'] }] }, '');
    const p = lr(W); s('PiSSA: the adapter holds the main part of W', 'rest = W − B_p A_p,   base = quant(rest)', ['W'], { 'B_p': [p.B, 'principal directions, trainable'], 'A_p': [p.A, 'principal directions, trainable'], rest: [sub(W, mul(p.B, p.A)), 'frozen residual; it is small, so it also quantizes with a finer step'] }, `largest entry: ${N3(amax(W))} in W, ${N3(amax(sub(W, mul(p.B, p.A))))} in the rest`);
  }
});
})();
