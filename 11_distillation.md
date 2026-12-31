---
title: "Knowledge Distillation & QAD"
description: "Learning from a teacher instead of labels: response (logit) distillation with temperature, feature and attention transfer, relation-based KD, self- and mutual distillation, data-free KD, sequence-level and on-policy distillation for LLMs, forward vs reverse KL, and quantization-aware distillation (QAD) — the 2026 recovery step for NVFP4."
techniques: [kdlogit, kdfeat, kdrel, at, selfkd, dml, dfkd, seqkd, qad, densekd, stepkd]
related:
  - { id: langmod-kd, why: "Distilling language models end to end, including reasoning models." }
  - { id: langmod-qtech, why: "Where QAD sits in the 2026 NVFP4 checkpoint pipeline." }
  - { id: training-kd, why: "The training loops that distillation losses plug into." }
---

[← Back to Contents](./README.md)

# Knowledge Distillation & QAD

> **The one-sentence version:** A trained network’s output distribution carries far more information per example than a label — which classes are similar, how confident to be, what the next token could plausibly be — so a compressed model recovers fastest by matching the original model, and in 2026 that is how quantized LLMs are brought back to full accuracy.

Distillation is the recovery lever of this atlas. It is rarely an optimization by itself — a distilled model is only cheaper because *something else* made it smaller: fewer layers, narrower layers, fewer bits, fewer experts. But almost every aggressive compression in practice ends with a distillation step: Minitron prunes then distils; ternary and 2-bit QAT distil; NVIDIA’s NVFP4 checkpoints use quantization-aware distillation; the small reasoning models of 2025–26 are distilled from large ones.

## Dark knowledge and temperature

A teacher that classifies an image as “tabby cat” with probability 0.9 also says *tiger cat 0.06, Egyptian cat 0.03, teapot 10⁻⁶*. Those small numbers encode the similarity structure of the classes — **dark knowledge** (Hinton et al., 2015). At temperature $T = 1$ they are nearly invisible to a cross-entropy gradient; softening both distributions with $T > 1$ amplifies them:

$$p_i^{(T)} = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)},\qquad \mathcal{L}_{\text{KD}} = (1-\lambda)\,\operatorname{CE}(y, p_s^{(1)}) + \lambda\,T^2\,\operatorname{KL}\!\big(p_t^{(T)} \,\|\, p_s^{(T)}\big).$$

The $T^2$ factor keeps the soft-target gradients on the same scale as the hard-label gradients, since softened gradients shrink as $1/T^2$.

<div class="lab" data-lab="kd" id="lab-kd"><noscript>Interactive lab: a teacher’s and a student’s class probabilities at temperature T, with the probability mass on non-top classes and forward and reverse KL.</noscript></div>

## Response (logit) distillation

{% include spec.html id="kdlogit" %}

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
X = torch.randn(20000, 32); W_true = torch.randn(32, 10)
y_clean = (X @ W_true).argmax(1)
y = torch.where(torch.rand(20000) < 0.2, torch.randint(0, 10, (20000,)), y_clean)    # 20 % label noise
Xte = torch.randn(4000, 32); yte = (Xte @ W_true).argmax(1)

def mlp(h): return nn.Sequential(nn.Linear(32, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 10))
def kd_loss(s_logits, t_logits, labels, T=4.0, lam=0.9):
    soft = F.kl_div(F.log_softmax(s_logits / T, -1), F.softmax(t_logits / T, -1), reduction="batchmean") * T * T
    return (1 - lam) * F.cross_entropy(s_logits, labels) + lam * soft

def train(model, n, loss_fn, steps=3000):
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    for _ in range(steps):
        i = torch.randint(0, n, (256,)); opt.zero_grad(); loss_fn(model, i).backward(); opt.step()
    return model
acc = lambda m: (m(Xte).argmax(1) == yte).float().mean().item()

teacher = train(mlp(512), 20000, lambda m, i: F.cross_entropy(m(X[i]), y[i]))
with torch.no_grad(): t_logits = teacher(X)
n_small = 2000                                                                       # the student sees 10 % of the data
student_ce = train(mlp(32), n_small, lambda m, i: F.cross_entropy(m(X[i]), y[i]))
student_kd = train(mlp(32), n_small, lambda m, i: kd_loss(m(X[i]), t_logits[i], y[i]))
print(f"teacher (512 wide, all data)  : {acc(teacher):.3f}")
print(f"student (32 wide), labels only: {acc(student_ce):.3f}")
print(f"student (32 wide), KD T=4     : {acc(student_kd):.3f}")
```

```text
teacher (512 wide, all data)  : 0.717
student (32 wide), labels only: 0.586
student (32 wide), KD T=4     : 0.736
```

With noisy labels and a tenth of the data, the student trained on the teacher’s soft targets generalises markedly better than one trained on the labels — and here even edges past its teacher, which over-fitted some of the label noise that its softened outputs then averaged away. Every example now carries a full distribution of information instead of one (possibly wrong) label.

<figure class="algo" data-intro="Offline logit distillation. For LLMs the teacher’s logits are often precomputed and stored as top-k (e.g. k = 64–128) per token to save storage.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Response distillation</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>teacher f_t (frozen), student f_s, data D, temperature T, mixing λ</div>
<ol class="algo-lines">
<li data-note="Teacher in eval mode, no gradients. For large teachers, run it once and cache its logits (top-k per position for LLMs).">for batch (x, y) in D:  z_t ← f_t(x) <i>▷ frozen, or cached</i></li>
<li class="i1" data-note="Student forward as usual.">z_s ← f_s(x)</li>
<li class="i1" data-note="Soften both distributions with the same temperature; KL from teacher to student, scaled by T² to keep gradient magnitudes comparable.">ℒ_soft ← T² · KL(softmax(z_t/T) ‖ softmax(z_s/T))</li>
<li class="i1" data-note="Optional hard-label term at T = 1. For LLM distillation λ is often 1 (pure KD).">ℒ ← (1 − λ) · CE(y, z_s) + λ · ℒ_soft</li>
<li class="i1" data-note="Only the student is updated.">update f_s</li>
</ol>
<div class="algo-sig"><b>out</b>a student that matches the teacher’s full output distribution</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

<details class="walk" id="walk-kdlogit" data-walk="kd/kdlogit"><summary>Logit distillation: learn from the teacher’s doubts</summary></details>

## Feature distillation and attention transfer

{% include spec.html id="kdfeat" %}

Logits are a narrow channel — one vector per example. **FitNets** (Romero et al., 2014) also match **intermediate representations**: a learned linear “regressor” maps the student’s hidden state to the teacher’s width, and an L2 loss pulls them together. For thin, deep students, hint-based training converges where logit KD alone does not. In LLM compression, matching hidden states (and attention outputs) layer by layer is how TinyBERT and the Minitron pipeline accelerate recovery after pruning — the pruned student starts close to the teacher, so a per-layer feature loss is well posed.

<details class="walk" id="walk-kdfeat" data-walk="kd/kdfeat"><summary>Feature distillation and attention transfer: match what is inside</summary></details>

{% include spec.html id="at" %}

**Attention transfer** (Zagoruyko & Komodakis, 2016) matches a cheaper summary for CNNs: the spatial map $\sum_c \vert A_c\vert^2$ of each feature tensor, normalised, so teacher and student need not share channel counts. For transformers the analogue is matching **self-attention distributions** — MiniLM (Wang et al., 2020) transfers the last layer’s attention maps and value relations, which sidesteps width mismatch entirely because attention matrices are tokens × tokens.

```python
import torch, torch.nn.functional as F
torch.manual_seed(1)
B, Ct, Cs, H, W = 8, 256, 64, 14, 14
A_t, A_s = torch.randn(B, Ct, H, W), torch.randn(B, Cs, H, W)      # different channel counts

def attention_map(A):                                   # Zagoruyko & Komodakis: normalised sum_c |A_c|^2
    return F.normalize(A.pow(2).mean(1).flatten(1), dim=1)
at_loss = (attention_map(A_t) - attention_map(A_s)).pow(2).sum(1).mean()

h_t, h_s = torch.randn(B, 197, 768), torch.randn(B, 197, 384)        # ViT tokens, teacher 768 wide, student 384
regressor = torch.nn.Linear(384, 768)                                  # FitNets hint regressor (trained with the student)
fit_loss = F.mse_loss(regressor(h_s), h_t)

q_t, k_t = torch.randn(B, 12, 197, 64), torch.randn(B, 12, 197, 64)   # MiniLM: match attention distributions
q_s, k_s = torch.randn(B, 12, 197, 32), torch.randn(B, 12, 197, 32)   # different head dim is fine
att = lambda q, k: F.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, -1)
minilm_loss = F.kl_div(att(q_s, k_s).log(), att(q_t, k_t), reduction="none").sum(-1).mean()   # KL per attention row
print(f"attention-transfer map shape {tuple(attention_map(A_s).shape)}, loss {at_loss.item():.4f}")
print(f"FitNets hint loss {fit_loss.item():.3f} | MiniLM attention-KL {minilm_loss.item():.3f}")
```

```text
attention-transfer map shape (8, 196), loss 0.0376
FitNets hint loss 1.334 | MiniLM attention-KL 0.991
```

## Distilling detectors and segmenters

{% include spec.html id="densekd" %}

A classifier has one output; a detector has thousands of positions, and most of them are background. Plain feature matching spends its loss on sky and road. Two fixes became standard:

- **Channel-wise distillation (CWD)** (Shu et al., 2021): turn each channel of the feature or logit map into a probability distribution over *positions* with a softmax, then use KL. Each channel then says “look here”, and flat background counts for less.
- **Focal and global distillation (FGD)** (Yang et al., 2022): separate foreground from background using the ground-truth boxes, weight by object size and attention, and add a term for relations across the image.

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
def cwd(s, t, T=4.0):                                              # s, t: (N, C, H, W); softmax over positions, per channel
    n, c = s.shape[:2]; s, t = s.flatten(2) / T, t.flatten(2) / T
    return T * T * F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1), log_target=True, reduction="sum") / (n * c)
teacher = 0.3 * torch.randn(1, 8, 40, 40); obj = (slice(None), slice(None), slice(10, 16), slice(20, 27)); teacher[obj] += 6.0
share = {}
for name, loss in (("MSE", lambda s: F.mse_loss(s, teacher)), ("CWD", lambda s: cwd(s, teacher))):
    s = (0.3 * torch.randn_like(teacher)).requires_grad_(); loss(s).backward(); g = s.grad.abs()
    share[name] = (g[obj].mean() / g.mean()).item()
print("object covers", f"{6 * 7 / 1600:.1%} of the map; gradient there relative to average:", {k: round(v, 1) for k, v in share.items()})
```

```text
object covers 2.6% of the map; gradient there relative to average: {'MSE': 12.2, 'CWD': 16.6}
```

Distil the neck (FPN) features and the classification logits first; box regression needs a teacher only where the teacher’s box is better than the student’s. This is also the recovery step after pruning a YOLO model ([Chapter 14](14_pruning.md)).

<details class="walk" id="walk-densekd" data-walk="kd/densekd"><summary>Distillation for detectors and segmenters: one distribution for each channel</summary></details>

## Relation-based distillation

{% include spec.html id="kdrel" %}

Instead of matching each example’s output, match the **geometry** of a batch. **RKD** (Park et al., 2019) penalises differences in normalised pairwise distances and in angles formed by triplets of embeddings; **CRD** (Tian et al., 2019) maximises mutual information between teacher and student representations with a contrastive objective. Relation losses are invariant to the embedding dimension and to rotations of the space — natural for retrieval and metric-learning students, where the distances *are* the product.

<details class="walk" id="walk-kdrel" data-walk="kd/kdrel"><summary>Relational distillation: copy the distances, not the points</summary></details>

## Self-distillation and online (mutual) distillation

{% include spec.html id="selfkd" %}

The teacher need not be a different model. **Born-again networks** (Furlanello et al., 2018) train a second generation of the *same* architecture on the first generation’s soft targets — and it beats its teacher. **Be Your Own Teacher** (Zhang et al., 2019) attaches classifiers at intermediate depths and distils the deepest one into the shallower ones — which is exactly the training an early-exit network needs (Chapter 17). Self-distillation across checkpoints (an EMA of the weights as teacher) is a standard regulariser in self-supervised learning.

<details class="walk" id="walk-selfkd" data-walk="kd/selfkd"><summary>Self-distillation: yesterday’s model teaches today’s</summary></details>

{% include spec.html id="dml" %}

**Deep mutual learning** (Zhang et al., 2017) removes the fixed teacher entirely: two or more students train simultaneously, each with its own cross-entropy plus a KL toward the others’ predictions. Peers regularise each other toward flatter, better-calibrated solutions, and each ends up more accurate than if trained alone — useful when no large teacher exists.

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(2)
X = torch.randn(3000, 32); W_true = torch.randn(32, 10); y = (X @ W_true + 1.5 * torch.randn(3000, 10)).argmax(1)
Xte = torch.randn(4000, 32); yte = (Xte @ W_true).argmax(1)
net = lambda: nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
acc = lambda m: (m(Xte).argmax(1) == yte).float().mean().item()

def train(models, mutual, steps=3000):
    opts = [torch.optim.Adam(m.parameters(), 2e-3) for m in models]
    for _ in range(steps):
        i = torch.randint(0, 3000, (128,)); logits = [m(X[i]) for m in models]
        for k, (m, o) in enumerate(zip(models, opts)):
            loss = F.cross_entropy(logits[k], y[i])
            if mutual:
                peers = [F.softmax(logits[j].detach(), -1) for j in range(len(models)) if j != k]
                loss = loss + sum(F.kl_div(F.log_softmax(logits[k], -1), p, reduction="batchmean") for p in peers) / len(peers)
            o.zero_grad(); loss.backward(); o.step()
    return models

alone = train([net(), net()], mutual=False); dml = train([net(), net()], mutual=True)
print(f"trained alone : {acc(alone[0]):.3f}, {acc(alone[1]):.3f}")
print(f"mutual (DML)  : {acc(dml[0]):.3f}, {acc(dml[1]):.3f}")
```

```text
trained alone : 0.792, 0.783
mutual (DML)  : 0.802, 0.801
```

<details class="walk" id="walk-dml" data-walk="kd/dml"><summary>Mutual learning: two students teach each other</summary></details>

## Data-free distillation

{% include spec.html id="dfkd" %}

When the training data cannot be shared — medical, on-device, customer models — synthesise it from the teacher. **DeepInversion** (Yin et al., 2020) optimises random images so that the batch statistics at every BatchNorm layer match the teacher’s stored running statistics (the ZeroQ idea of Chapter 6), plus an image prior and a competition term with the student so the synthetic set covers what the student gets wrong. **DAFL** trains a generator instead. For LLMs the problem is easier: the teacher can simply **write its own training text** — sampling from the model is the data-free distillation of LLM-QAT (Chapter 10) and of many small-model pipelines.

<details class="walk" id="walk-dfkd" data-walk="kd/dfkd"><summary>Data-free distillation: the teacher dreams up its own examples</summary></details>

## Distilling language models

{% include spec.html id="seqkd" %}

Autoregressive models add two choices: *what sequences* to distil on, and *which divergence*.

- **Word-level KD** matches the teacher’s next-token distribution at every position of a fixed corpus — the default, and what LLM pre-training distillation uses (Gemma 2’s smaller models and Llama 3.2 1B/3B were trained against larger models’ logits, as reported by their developers). Teacher logits are usually stored as top-k per position.
- **Sequence-level KD** (Kim & Rush, 2016) trains on sequences the teacher *generates* — just SFT on teacher outputs. This is how DeepSeek-R1’s distilled Qwen and Llama models were made (fine-tuned on ~800 k R1-generated samples, reported).
- **On-policy KD** fixes exposure bias: the *student* generates, the teacher scores every token of the student’s sequence, and the student minimises a divergence on its own distribution. **GKD** (Agarwal et al., 2023) mixes on- and off-policy data with a generalized Jensen–Shannon divergence; **MiniLLM** (Gu et al., 2023) optimises reverse KL with a policy-gradient method.

**Forward or reverse KL?** Forward KL $\operatorname{KL}(p_t\Vert p_s)$ punishes the student for missing any mode of the teacher — it spreads mass to cover everything (mode-covering). Reverse KL $\operatorname{KL}(p_s\Vert p_t)$ punishes the student for putting mass where the teacher has none — it picks a mode and commits (mode-seeking). A small student that cannot represent all the teacher’s modes generates better text with reverse KL; a quantized student, which *can* represent nearly everything, is usually best served by forward KL.

```python
import numpy as np
from scipy.optimize import minimize
x = np.linspace(-8, 8, 4001); dx = x[1] - x[0]
gauss = lambda m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
p = 0.5 * gauss(-2.5, 0.7) + 0.5 * gauss(2.5, 0.7)                 # bimodal teacher
kl = lambda a, b: np.sum(a * np.log((a + 1e-300) / (b + 1e-300))) * dx

def fit(direction):
    obj = lambda th: kl(p, gauss(th[0], np.exp(th[1]))) if direction == "forward" else kl(gauss(th[0], np.exp(th[1])), p)
    r = min((minimize(obj, [m0, 0.0], method="Nelder-Mead") for m0 in (-3, 0.3, 3)), key=lambda r: r.fun)
    return r.x[0], np.exp(r.x[1])
for d in ("forward", "reverse"):
    m, s = fit(d); print(f"{d:7s} KL best single Gaussian: mean {m:+.2f}, std {s:.2f}")
print("teacher: two modes at -2.50 and +2.50, each std 0.70")
```

```text
forward KL best single Gaussian: mean +0.00, std 2.60
reverse KL best single Gaussian: mean +2.50, std 0.70
teacher: two modes at -2.50 and +2.50, each std 0.70
```

{% include recipe.html id="llm-smaller" %}

<details class="walk" id="walk-seqkd" data-walk="kd/seqkd"><summary>Distilling language models: whose text is graded?</summary></details>

## Step distillation for diffusion models

{% include spec.html id="stepkd" %}

A diffusion model’s cost is the number of denoising steps times the cost of the network. Quantization shrinks the second factor; **step distillation** shrinks the first, usually by more.

- **Consistency models** (Song et al., 2023) train the network so that every point on one denoising trajectory maps to the same final image. One jump then replaces many small steps.
- **Distribution matching (DMD2)** (Yin et al., 2024) does not follow trajectories. It trains the few-step student so that its *distribution* of images matches the teacher’s, using the difference of two score networks as the gradient, plus an adversarial loss.

By 2026, few-step models are released officially next to the base model: Black Forest Labs ships FLUX.2 [klein] distilled to 4 steps, against 50 for its base version. Distil the steps first, then quantize ([Chapter 15](15_low_rank_and_sharing.md), SVDQuant). Fewer steps leave less opportunity for errors to average out, so check quality again at the low step count. Feature caching ([Chapter 17](17_dynamic_inference.md)) relies on neighbouring steps being similar and is of little use once only four remain.

<details class="walk" id="walk-stepkd" data-walk="kd/stepkd"><summary>Step distillation: two teacher steps in one</summary></details>

## Quantization-aware distillation (QAD)

{% include spec.html id="qad" %}

QAD is QAT (Chapter 10) whose loss is the KL divergence to the **frozen, full-precision version of the same model** instead of the task loss. NVIDIA’s 2026 report on NVFP4 found it decisively better than QAT with task loss for modern LLMs:

- Post-training pipelines (SFT, preference tuning, RL) end at a point that is *not* a minimum of any loss you can reconstruct — re-running SFT data through a quantized student pulls it away from the RL-tuned behaviour. Matching the BF16 model’s distribution pulls it back to exactly that behaviour.
- QAD is **robust to data coverage**: partial-domain data still recovers accuracy across domains, because every token carries the teacher’s full distribution, not one label.
- Recovery was reported to near-BF16 accuracy on Nemotron models and reasoning models (AceReason Nemotron), after NVFP4 PTQ alone had lost a few points; a 2026 Nemotron 3.5 follow-up reported median accuracy recovery from about 96 % to over 99 % of BF16 at identical memory.

<figure class="algo" data-intro="QAD in the 2026 NVFP4 workflow. The teacher and student are the same network; only the student is quantized.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Quantization-aware distillation (QAD)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>BF16 model M, target format (e.g. NVFP4 W4A4 + FP8 KV), distillation data D (a few B tokens)</div>
<ol class="algo-lines">
<li data-note="The teacher is the original BF16 model, frozen. Nothing about it changes.">teacher ← M (BF16, frozen)</li>
<li data-note="Start the student from the best PTQ you have — MSE block scales, AutoQuantize fallbacks — so QAD starts near the answer.">student ← PTQ(M) <i>▷ fake-quant nodes, calibrated scales</i></li>
<li data-note="For each batch: both models see the same tokens.">for batch x in D:</li>
<li class="i1" data-note="Teacher distributions at every position (top-k logits are enough in practice).">p_t ← softmax(teacher(x))</li>
<li class="i1" data-note="Student forward through fake-quantized weights and activations.">p_s ← softmax(student(x))</li>
<li class="i1" data-note="Token-level KL to the teacher — no labels, no task loss. Forward KL: the quantized student can represent the teacher’s modes.">ℒ ← mean_tokens KL(p_t ‖ p_s)</li>
<li class="i1" data-note="Update the student’s master weights (and optionally learned scales, e.g. LSQ) through the STE.">update student (STE; low LR, ~1 % of pre-training LR)</li>
<li data-note="Export the real NVFP4 checkpoint from the student’s final weights and scales.">export quantized checkpoint</li>
</ol>
<div class="algo-sig"><b>out</b>a quantized model whose distribution matches the original’s — recovered to near-BF16 accuracy</div>
</div>
<div class="algo-note"></div>
</div>
</figure>

```python
import torch, torch.nn as nn, torch.nn.functional as F, copy
torch.manual_seed(3)
X = torch.randn(20000, 32); W_true = torch.randn(32, 10)
y = torch.where(torch.rand(20000) < 0.15, torch.randint(0, 10, (20000,)), (X @ W_true).argmax(1))
Xte = torch.randn(4000, 32)

class FQ(torch.autograd.Function):                       # 3-bit symmetric fake quant with STE
    @staticmethod
    def forward(ctx, w): s = w.abs().amax(1, keepdim=True) / 3; return (w / s).round().clamp(-3, 3) * s
    @staticmethod
    def backward(ctx, g): return g
class QLin(nn.Linear):
    def forward(self, x): return F.linear(x, FQ.apply(self.weight), self.bias)

def net(cls): return nn.Sequential(cls(32, 256), nn.ReLU(), cls(256, 256), nn.ReLU(), cls(256, 10))
teacher = net(nn.Linear); opt = torch.optim.Adam(teacher.parameters(), 2e-3)
for _ in range(4000):
    i = torch.randint(0, 20000, (256,)); opt.zero_grad(); F.cross_entropy(teacher(X[i]), y[i]).backward(); opt.step()

def student(): s = net(QLin); s.load_state_dict(teacher.state_dict()); return s
def finetune(s, objective, steps=600):
    o = torch.optim.Adam(s.parameters(), 3e-4)
    for _ in range(steps):
        i = torch.randint(0, 2000, (256,))                 # only a 10 % slice of the data is available
        with torch.no_grad(): t = teacher(X[i])
        out = s(X[i])
        loss = F.cross_entropy(out, y[i]) if objective == "task" else F.kl_div(F.log_softmax(out, -1), F.softmax(t, -1), reduction="batchmean")
        o.zero_grad(); loss.backward(); o.step()
    return s

with torch.no_grad():
    tl = teacher(Xte)
    def report(name, s):
        out = s(Xte); kl = F.kl_div(F.log_softmax(out, -1), F.softmax(tl, -1), reduction="batchmean").item()
        agree = (out.argmax(1) == tl.argmax(1)).float().mean().item()
        print(f"{name:22s} KL to teacher {kl:.4f} | top-1 agreement with teacher {agree:.3f}")
    report("3-bit PTQ (no training)", student())
report_q = finetune(student(), "task"); report_d = finetune(student(), "kd")
with torch.no_grad():
    report("3-bit QAT (task loss)", report_q); report("3-bit QAD (KL to FP)", report_d)
```

```text
3-bit PTQ (no training) KL to teacher 1.4563 | top-1 agreement with teacher 0.654
3-bit QAT (task loss)  KL to teacher 0.7623 | top-1 agreement with teacher 0.771
3-bit QAD (KL to FP)   KL to teacher 0.6245 | top-1 agreement with teacher 0.783
```

```python
# no-run — ModelOpt: NVFP4 PTQ then QAD with a frozen BF16 teacher (Hugging Face Trainer integration)
import modelopt.torch.quantization as mtq
import modelopt.torch.distill as mtd

student = mtq.quantize(model, mtq.NVFP4_DEFAULT_CFG, forward_loop=calibrate)       # PTQ start point
config = {"teacher_model": teacher_bf16, "criterion": mtd.LogitsDistillationLoss(), "loss_balancer": None}
distill_model = mtd.convert(student, mode=[("kd_loss", config)])                 # KL(teacher || student) on logits
# ... train distill_model with a low LR on a few billion tokens, then export:
# from modelopt.torch.export import export_hf_checkpoint; export_hf_checkpoint(student, export_dir="model-nvfp4-qad")
```

<details class="walk" id="walk-qad" data-walk="kd/qad"><summary>Quantization-aware distillation: the float model teaches its quantized copy</summary></details>

## Fine-tuning after distillation

Distillation and fine-tuning compose in both orders. **Distil then fine-tune** when the deployment task differs from the distillation data: the distilled student is a better initialisation than a student trained from scratch, and a short task fine-tune (LoRA is enough, Chapter 12) specialises it. **Fine-tune then distil** when the task-tuned large model is the teacher — the standard way to produce small task models. For quantized deployment, apply QAD *last*, against the final fine-tuned BF16 model, so the quantized student inherits exactly the behaviour you validated.

<div class="callout ponder"><span class="ct">Open question</span>
<p>Students sometimes beat their teachers (born-again networks, distilled reasoning models on narrow tasks). If the teacher’s distribution is the target, how can the student exceed it — and what does that say about what distillation is actually transferring: knowledge, or a better-conditioned optimisation problem?</p>
</div>

## Crossing over: distillation habits worth copying

- **LLM → CNN: drop the labels.** QAD uses only the KL to the original network. For a quantized or pruned CNN the same loss works, and it lets you use unlabelled images from the deployment camera. That is usually better than more epochs on the public training set.
- **LLM → CNN: generate the data.** LLMs train on teacher-written text. For vision, a text-to-image model can produce rare cases, such as snow or night, and the teacher labels them.
- **CNN → LLM: weight the positions.** CWD and FGD avoid learning background. The LLM counterpart is to weight the KL toward tokens where the teacher is confident and the student is wrong, instead of averaging over every filler token.
- **CNN → LLM: match features early.** FitNets-style hints return in layer-wise and block-wise LLM distillation after pruning (Minitron adds hidden-state losses).

## Key Takeaways

- Soft targets carry similarity structure (dark knowledge); temperature exposes it and T² keeps gradients balanced.
- Feature, attention and relation losses add signal beyond logits — essential for thin students and pruned models.
- Self- and mutual distillation improve models without a separate teacher; data-free KD synthesises the data.
- For LLMs: word-level KD for pre-training-scale distillation, sequence-level KD for cheap SFT-style transfer, on-policy KD to fix exposure bias; reverse KL for small students, forward KL for quantized ones.
- QAD — KL to the frozen BF16 model — is the 2026 recovery step for NVFP4 and other aggressive quantization; it is robust to post-RL models and partial data.
- In dense prediction, distil per-channel spatial maps or separate foreground from background; otherwise the student learns background.
- For diffusion, distil the number of steps before you quantize the network.

## Check Yourself

<details class="check"><summary>Why multiply the soft-target KL by T²?</summary>
<p>The gradient of the softened KL with respect to the student logits scales as 1/T² for large T (both distributions flatten and their difference shrinks). Multiplying by T² keeps the soft-target term’s gradient magnitude comparable to the hard-label term as T changes.</p></details>
<details class="check"><summary>How can attention transfer work when teacher and student have different channel counts?</summary>
<p>It matches a channel-reduced summary — the normalised spatial map $\sum_c \vert A_c\vert^2$ — whose shape depends only on spatial size (H × W), not on channels. MiniLM similarly matches attention matrices, which are tokens × tokens regardless of hidden width.</p></details>
<details class="check"><summary>A 1 B student must imitate a 70 B teacher that writes in several distinct styles. Forward or reverse KL, and why?</summary>
<p>Reverse KL (mode-seeking): the small student cannot represent every mode; forward KL would make it spread probability across all styles and produce incoherent mixtures, while reverse KL lets it commit to modes it can represent well.</p></details>
<details class="check"><summary>Why does QAD beat QAT with the task loss for an RL-tuned LLM?</summary>
<p>The RL-tuned model is not at a minimum of the SFT/task loss; training the quantized student on that loss moves it toward the pre-RL behaviour. KL to the frozen RL-tuned BF16 model directly targets the behaviour you want to preserve, and every token supplies a full distribution, so partial data suffices.</p></details>
<details class="check"><summary>What is exposure bias, and how does on-policy distillation fix it?</summary>
<p>A model trained only on teacher (or human) prefixes never sees its own mistakes during training, so errors compound at generation time. On-policy KD trains on sequences the student itself generates, with the teacher providing the target distribution at each step — the student learns to recover from its own states.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Distilling the Knowledge in a Neural Network | Hinton, Vinyals & Dean, 2015 | [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) | Soft targets, temperature, T² |
| FitNets | Romero et al., ICLR 2015 | [arXiv:1412.6550](https://arxiv.org/abs/1412.6550) | Hint-based feature KD |
| Paying More Attention to Attention | Zagoruyko & Komodakis, ICLR 2017 | [arXiv:1612.03928](https://arxiv.org/abs/1612.03928) | Attention transfer |
| MiniLM | Wang et al., NeurIPS 2020 | [arXiv:2002.10957](https://arxiv.org/abs/2002.10957) | Self-attention distillation |
| Relational Knowledge Distillation | Park et al., CVPR 2019 | [arXiv:1904.05068](https://arxiv.org/abs/1904.05068) | Distance and angle losses |
| Contrastive Representation Distillation | Tian et al., ICLR 2020 | [arXiv:1910.10699](https://arxiv.org/abs/1910.10699) | CRD |
| Born-Again Neural Networks | Furlanello et al., ICML 2018 | [arXiv:1805.04770](https://arxiv.org/abs/1805.04770) | Self-distillation |
| Be Your Own Teacher | Zhang et al., ICCV 2019 | [arXiv:1905.08094](https://arxiv.org/abs/1905.08094) | Deep-to-shallow self-distillation |
| Deep Mutual Learning | Zhang et al., CVPR 2018 | [arXiv:1706.00384](https://arxiv.org/abs/1706.00384) | Online peer distillation |
| Dreaming to Distill (DeepInversion) | Yin et al., CVPR 2020 | [arXiv:1912.08795](https://arxiv.org/abs/1912.08795) | Data-free KD |
| Data-Free Learning of Student Networks (DAFL) | Chen et al., ICCV 2019 | [arXiv:1904.01186](https://arxiv.org/abs/1904.01186) | Generator-based data-free KD |
| Sequence-Level Knowledge Distillation | Kim & Rush, EMNLP 2016 | [arXiv:1606.07947](https://arxiv.org/abs/1606.07947) | Sequence-level KD |
| On-Policy Distillation of Language Models (GKD) | Agarwal et al., ICLR 2024 | [arXiv:2306.13649](https://arxiv.org/abs/2306.13649) | On-policy KD, generalized JSD |
| MiniLLM | Gu et al., ICLR 2024 | [arXiv:2306.08543](https://arxiv.org/abs/2306.08543) | Reverse-KL distillation |
| DistilBERT | Sanh et al., 2019 | [arXiv:1910.01108](https://arxiv.org/abs/1910.01108) | Transformer distillation |
| Gemma 2 | Gemma Team, 2024 | [arXiv:2408.00118](https://arxiv.org/abs/2408.00118) | Distillation for small LLMs |
| DeepSeek-R1 | DeepSeek-AI, 2025 | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) | Distilled reasoning models |
| Quantization-Aware Distillation for NVFP4 Inference Accuracy Recovery | NVIDIA, 2026 | [arXiv:2601.20088](https://arxiv.org/abs/2601.20088) | QAD |
| Developing Nemotron 3.5 Lightning NVFP4 with QAD | NVIDIA, 2026 | [developer.nvidia.com](https://developer.nvidia.com/blog/developing-nemotron-3-5-lightning-nvfp4-with-qad-using-nvidia-model-optimizer/) | QAD recovery figures |
| Channel-wise Knowledge Distillation for Dense Prediction | Shu et al., ICCV 2021 | [arXiv:2011.13256](https://arxiv.org/abs/2011.13256) | CWD |
| Focal and Global Knowledge Distillation for Detectors | Yang et al., CVPR 2022 | [arXiv:2111.11837](https://arxiv.org/abs/2111.11837) | FGD |
| Consistency Models | Song et al., ICML 2023 | [arXiv:2303.01469](https://arxiv.org/abs/2303.01469) | One-step generation |
| Improved Distribution Matching Distillation (DMD2) | Yin et al., NeurIPS 2024 | [arXiv:2405.14867](https://arxiv.org/abs/2405.14867) | Few-step students |
| FLUX.2 [klein] | Black Forest Labs, 2026 | [blog](https://bfl.ai/blog/flux2-klein-towards-interactive-visual-intelligence) | Released 4-step distilled models |

---

**Next:** [Chapter 12 — LoRA, QLoRA & Variants](12_lora_peft.md) — training a compressed model cheaply: low-rank adapters, quantized bases, and how to get the result back into a deployable format.

[← Back to Contents](./README.md)
