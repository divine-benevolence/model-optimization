#!/usr/bin/env python3
"""Measure LLM compression techniques on real ImageNet CNNs (the numbers behind Chapter 23).

Weights : timm checkpoints from the pytorch-image-models GitHub releases.
Images  : Imagenette (fast.ai), the ten-class ImageNet subset. Predictions stay 1000-way.
          256 training images calibrate; validation images evaluate. No image is used for both.
Scheme  : every conv and linear layer, first and last layer at 8 bits (the usual CNN convention).
          Weights are symmetric, one scale per output channel, unless a row says otherwise.
          Calibration patches come from one pass of the FP32 model and are shared by every method, so
          the methods differ only in how they round (production tools re-capture layer by layer).

  python tools/crossover_bench.py MODEL WEIGHTS.pth IMAGENETTE_DIR OUT.json [--eval N] [--only a,b]
  MODEL is any timm name, e.g. resnet18, mobilenetv2_100, resnet50.
"""
import argparse, copy, glob, json, math, os, random, time
import torch, torch.nn as nn, torch.nn.functional as F

CLASSES = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
           "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}


# ---------------------------------------------------------------- checkpoints
def safe_load(path):
    """Tensors only. Old checkpoints use a pre-zip pickle that weights_only=True rejects; read it with an
    unpickler that can build ordered dicts and tensors and nothing else, so a file cannot run code."""
    import collections, pickle, struct, zipfile
    if zipfile.is_zipfile(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    dt = {"FloatStorage": torch.float32, "HalfStorage": torch.float16, "LongStorage": torch.int64, "IntStorage": torch.int32}
    blobs, views = {}, []
    def rebuild(key, offset, size, stride, *_):
        t = [key, offset, size, stride]; views.append(t); return t
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if (mod, name) == ("collections", "OrderedDict"): return collections.OrderedDict
            if (mod, name) == ("torch._utils", "_rebuild_tensor_v2"): return rebuild
            if mod == "torch" and name in dt: return dt[name]
            raise pickle.UnpicklingError(f"refusing {mod}.{name}")
        def persistent_load(self, pid):
            _, dtype, key, _, numel, _ = pid; blobs[key] = [dtype, numel]; return key
    with open(path, "rb") as f:
        for _ in range(3): U(f).load()                                       # magic number, protocol, system info
        obj = U(f).load(); keys = U(f).load()
        for k in keys:
            n = struct.unpack("<q", f.read(8))[0]; dtype = blobs[k][0]
            blobs[k] = torch.frombuffer(bytearray(f.read(n * torch.empty(0, dtype=dtype).element_size())), dtype=dtype)
    get = lambda v: torch.as_strided(blobs[v[0]], v[2], v[3], v[1]).clone()
    obj = obj.get("state_dict", obj)
    return collections.OrderedDict((k, get(v)) for k, v in obj.items() if isinstance(v, list))


# ---------------------------------------------------------------- data
def load(root, split, n, tf, cache):
    if os.path.exists(cache):
        return torch.load(cache)
    from PIL import Image
    per, xs, ys = n // 10, [], []
    for wnid, y in CLASSES.items():
        files = sorted(glob.glob(f"{root}/{split}/{wnid}/*"))
        random.Random(0).shuffle(files)
        for f in files[:per]:
            xs.append(tf(Image.open(f).convert("RGB"))); ys.append(y)
    d = (torch.stack(xs), torch.tensor(ys)); torch.save(d, cache)
    return d


# ---------------------------------------------------------------- layer view: every layer is y = W x on patches
def patches(m, x, limit=None):
    """Inputs of a layer as (groups, d, samples): a conv is a linear layer applied to every patch."""
    if isinstance(m, nn.Linear):
        X = x.reshape(-1, x.shape[-1]).T[None]
    else:
        g = m.groups
        X = F.unfold(x, m.kernel_size, m.dilation, m.padding, m.stride)      # (N, C*k*k, L)
        if limit:                                                            # a random subset of positions
            X = X[:, :, torch.randperm(X.shape[-1])[:limit]]
        X = X.permute(1, 0, 2).reshape(x.shape[1], m.kernel_size[0] * m.kernel_size[1], -1)
        X = X.reshape(g, -1, X.shape[-1])
    return X


def as_matrix(m):                                                            # (groups, out/g, d)
    g = getattr(m, "groups", 1)
    return m.weight.data.reshape(g, m.weight.shape[0] // g, -1)


@torch.no_grad()
def capture_all(model, x, bs=64):
    """One FP32 pass: a random sample of input patches for every layer, plus 32 raw inputs for activation ranges."""
    store = {n: ([], []) for n, _ in layers(model)}; hs = []
    for n, m in layers(model):
        def hook(mod, inp, n=n):
            store[n][0].append(patches(mod, inp[0], 32)); store[n][1].append(inp[0][:8].clone())
        hs.append(m.register_forward_pre_hook(hook))
    for i in range(0, len(x), bs): model(x[i:i + bs])
    for h in hs: h.remove()
    return {n: (torch.cat(a, -1), torch.cat(b)) for n, (a, b) in store.items()}


# ---------------------------------------------------------------- quantizers for W: (g, r, d)
def scale_of(W, bits, how):
    q = 2 ** (bits - 1) - 1
    amax = W.abs().amax(-1, keepdim=True).clamp(min=1e-9)
    if how == "absmax": return amax / q
    best, s = torch.full_like(amax, float("inf")), amax / q
    for r in torch.linspace(0.3, 1.0, 36):                                   # clip searched on the weight MSE
        t = amax * r / q
        e = ((torch.clamp(torch.round(W / t), -q - 1, q) * t - W) ** 2).sum(-1, keepdim=True)
        s = torch.where(e < best, t, s); best = torch.minimum(e, best)
    return s


def rnd(W, s, bits):
    q = 2 ** (bits - 1) - 1
    return torch.clamp(torch.round(W / s), -q - 1, q) * s


def rtn(W, X, bits, how="mse"): return rnd(W, scale_of(W, bits, how), bits)


CHOL = {}
def hinv_chol(X, key, damp=0.01):
    if key in CHOL: return CHOL[key]
    d = X.shape[1]
    H = 2 * X @ X.transpose(1, 2) / X.shape[2]
    dg = torch.diagonal(H, dim1=1, dim2=2); dead = dg == 0
    H = H + torch.diag_embed(dead.float() + damp * dg.mean(-1, keepdim=True) + 1e-8)
    CHOL[key] = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True), dead
    return CHOL[key]


def gptq(W, X, bits, how="mse", order=True, block=128, sparsity=None):
    """Frantar's GPTQ, batched over groups. With `sparsity`, the same update prunes instead: SparseGPT."""
    g, r, d = W.shape
    s = scale_of(W, bits, how) if sparsity is None else None
    key = X.data_ptr()
    perm = torch.argsort((X ** 2).sum(-1), dim=-1, descending=True) if order else torch.arange(d).expand(g, d)
    inv = torch.argsort(perm, dim=-1)
    W = torch.gather(W, 2, perm[:, None].expand(g, r, d)).clone()
    X = torch.gather(X, 1, perm[:, :, None].expand_as(X)) if key not in CHOL else X
    U, dead = hinv_chol(X, key)
    W.masked_fill_(dead[:, None], 0)
    Q = torch.zeros_like(W)
    for i in range(0, d, block):
        j2 = min(i + block, d); E = torch.zeros(g, r, j2 - i)
        if sparsity is not None:
            score = W[:, :, i:j2] ** 2 / torch.diagonal(U, dim1=1, dim2=2)[:, None, i:j2] ** 2
            k = max(1, min(j2 - i, int(round(sparsity * (j2 - i)))))
            M = score <= torch.kthvalue(score, k, dim=-1, keepdim=True).values
        for j in range(i, j2):
            w = W[:, :, j]
            q = rnd(w[..., None], s, bits)[..., 0] if sparsity is None else torch.where(M[:, :, j - i], 0., w)
            e = (w - q) / U[:, j, j][:, None]
            Q[:, :, j] = q; E[:, :, j - i] = e
            W[:, :, j + 1:j2] -= e[..., None] * U[:, None, j, j + 1:j2]
        W[:, :, j2:] -= E @ U[:, i:j2, j2:]
    return torch.gather(Q, 2, inv[:, None].expand(g, r, d))


def awq(W, X, bits, cin_k=1):
    """Activation-aware scaling per input channel; the inverse folds into the previous layer across a ReLU."""
    g, r, d = W.shape
    a = X.abs().mean(-1).reshape(g, -1, cin_k).mean(-1).clamp(min=1e-6)      # one value per input channel
    best, out = None, None
    Y = W @ X
    for alpha in torch.linspace(0, 1, 11):
        s = a ** alpha; s = (s / (s.amax(-1, keepdim=True) * s.amin(-1, keepdim=True)).sqrt())
        s = s.repeat_interleave(cin_k, dim=-1)[:, None]
        Wq = rtn(W * s, None, bits) / s
        e = ((Wq @ X - Y) ** 2).sum((1, 2), keepdim=True)
        if best is None: best, out = e, Wq
        else: out = torch.where(e < best, Wq, out); best = torch.minimum(best, e)
    return out


def adaround(W, X, bits, iters=600, lr=2e-2):
    """Learned rounding (what several CNN toolkits ship under the name 'gradient-based PTQ')."""
    s = scale_of(W, bits, "mse"); q = 2 ** (bits - 1) - 1
    fl = torch.floor(W / s); rest = (W / s - fl)
    V = torch.log((rest + 0.1) / (1.1 - rest)).requires_grad_(True)
    h = lambda: (torch.sigmoid(V) * 1.2 - 0.1).clamp(0, 1)
    opt = torch.optim.Adam([V], lr=lr); n = X.shape[2]
    pw = (W @ X[:, :, :1024]).pow(2).mean()
    for t in range(iters):
        i = torch.randint(0, n, (256,)); Xb = X[:, :, i]
        soft = torch.clamp(fl + h(), -q - 1, q) * s
        loss = (((soft - W) @ Xb) ** 2).mean() / pw
        if t > 0.2 * iters:
            beta = 20 - 18 * (t / iters - 0.2) / 0.8
            loss = loss + 0.02 * (1 - (2 * h() - 1).abs().pow(beta)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return (torch.clamp(fl + (h() >= 0.5).float(), -q - 1, q) * s).detach()


E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
def fp4(x, block=16):
    """NVFP4-style: E2M1 codes with one scale per 16 values of the last dimension (scale kept at 4 significant bits)."""
    d = x.shape[-1]; pad = (-d) % block
    y = F.pad(x, (0, pad)).unflatten(-1, (-1, block))
    s = y.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 6
    e = torch.floor(torch.log2(s)); s = torch.round(s / 2 ** e * 8) / 8 * 2 ** e
    mid = (E2M1[1:] + E2M1[:-1]) / 2
    z = E2M1[torch.bucketize((y / s).abs().contiguous(), mid)] * torch.sign(y) * s
    return z.flatten(-2)[..., :d]


def magnitude(W, X, sp):
    k = max(1, int(round(sp * W[0].numel())))
    t = torch.kthvalue(W.abs().flatten(1), k, dim=-1).values[:, None, None]
    return torch.where(W.abs() <= t, 0., W)


def wanda(W, X, sp):
    S = W.abs() * X.norm(dim=-1)[:, None]
    k = max(1, int(round(sp * W.shape[-1])))
    return torch.where(S <= torch.kthvalue(S, k, dim=-1, keepdim=True).values, 0., W)


# ---------------------------------------------------------------- activation quantizers (layer inputs)
class ActQ:
    def __init__(self, bits, x=None, mode="tensor", smooth=None):
        self.bits, self.mode, self.smooth = bits, mode, smooth
        if mode in ("tensor", "hadamard"):
            v = self.pre(x).flatten()
            v = v[torch.randperm(len(v))[:200000]]
            n = 2 ** bits - 1; lo, hi = min(v.min().item(), 0.), v.max().item(); best = (1e30, 1., 0.)
            for r in torch.linspace(0.1, 1, 46).tolist():
                s = (hi - lo) * r / n; z = round(-lo * r / s)
                e = (((torch.clamp(torch.round(v / s) + z, 0, n) - z) * s - v) ** 2).mean().item()
                if e < best[0]: best = (e, s, z)
            _, self.s, self.z = best
    def pre(self, x):
        c = 1 if x.dim() == 4 else -1
        if self.smooth is not None: x = x / self.smooth.view([-1 if i == c % x.dim() else 1 for i in range(x.dim())])
        if self.mode == "hadamard": x = had(x.movedim(c, -1) * signs(x.shape[c])).movedim(-1, c)
        return x
    def post(self, x):
        c = 1 if x.dim() == 4 else -1
        if self.mode == "hadamard": x = (had(x.movedim(c, -1)) * signs(x.shape[c])).movedim(-1, c)
        if self.smooth is not None: x = x * self.smooth.view([-1 if i == c % x.dim() else 1 for i in range(x.dim())])
        return x
    def __call__(self, m, inp):
        x = inp[0]
        if self.mode == "fp4":
            c = 1 if x.dim() == 4 else -1
            return (fp4(x.movedim(c, -1)).movedim(-1, c),)
        n = 2 ** self.bits - 1
        y = self.pre(x)
        return (self.post((torch.clamp(torch.round(y / self.s) + self.z, 0, n) - self.z) * self.s),)


def signs(d):
    """Random sign flips. Without them the positive mean of ReLU outputs adds up in the first coefficient and makes a new outlier."""
    return 2. * torch.randint(0, 2, (d,), generator=torch.Generator().manual_seed(d)) - 1


def had(x):
    """Orthonormal Walsh-Hadamard over the last dimension; the largest power of two divides the width into blocks."""
    d = x.shape[-1]; b = d & -d; y = x.unflatten(-1, (-1, b)).clone(); h = 1
    while h < b:
        y = y.unflatten(-1, (-1, 2, h)); y = torch.stack([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], -2).flatten(-3); h *= 2
    return (y / math.sqrt(b)).flatten(-2)


# ---------------------------------------------------------------- driver
def layers(model): return [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def is_dw(m): return isinstance(m, nn.Conv2d) and m.groups == m.in_channels and m.groups > 1


@torch.no_grad()
def compress(model, calib, cap, wfun=None, wbits=4, act=None, abits=8, smooth=False, bnre=False, bc=False):
    model = copy.deepcopy(model).eval(); L = layers(model); torch.manual_seed(0)
    for i, (name, m) in enumerate(L):
        edge = i in (0, len(L) - 1)
        X, x = cap[name]
        W = as_matrix(m); k2 = m.weight[0, 0].numel() if isinstance(m, nn.Conv2d) else 1
        sm = None
        if smooth and act and not edge and not is_dw(m):                     # SmoothQuant, alpha = 0.5
            g = getattr(m, "groups", 1); c = 1 if x.dim() == 4 else -1
            a = x.abs().movedim(c, 0).flatten(1).amax(1).clamp(min=1e-5)
            wmax = W.abs().reshape(g, W.shape[1], -1, k2).amax((1, 3)).flatten().clamp(min=1e-5)
            sm = (a / wmax).sqrt(); sm = sm / sm.log().mean().exp()
        if wfun is not None:
            if edge: Wq = rtn(W, X, 8) if wfun.__name__ not in ("magnitude", "wanda") and not wfun.__name__.startswith("sp_") else W
            elif wfun is awq: Wq = awq(W, X, wbits, k2)
            elif wfun is adaround:
                with torch.enable_grad(): Wq = adaround(W, X, wbits)
            else: Wq = wfun(W, X, wbits)
            if sm is not None:
                s = sm.reshape(W.shape[0], 1, -1, 1).expand(-1, -1, -1, k2).reshape(W.shape[0], 1, -1)
                Wq = rtn(W * s, None, 8 if edge else wbits) / s
            if bc:                                                           # bias correction: remove the mean output shift
                shift = ((Wq - W) @ X.mean(-1, keepdim=True)).reshape(-1)
                m.bias = nn.Parameter((m.bias.data if m.bias is not None else 0) - shift)
            m.weight.data = Wq.reshape(m.weight.shape).contiguous()
        if act:
            md = "tensor" if edge else act
            m.register_forward_pre_hook(ActQ(8 if edge else abits, x, md, sm))
    if bnre:                                                                 # BatchNorm re-estimation, no labels, no gradients
        bns = [b for b in model.modules() if isinstance(b, nn.BatchNorm2d)]
        for b in bns: b.reset_running_stats(); b.momentum = None; b.train()
        for i in range(0, len(calib), 64): model(calib[i:i + 64])
        for b in bns: b.eval()
    return model


@torch.no_grad()
def evaluate(model, x, y, ref=None):
    out = torch.cat([model(x[i:i + 100]) for i in range(0, len(x), 100)]); p = out.argmax(1)
    r = {"top1": 100 * (p == y).float().mean().item()}
    if ref is not None:
        r["agree"] = 100 * (p == ref.argmax(1)).float().mean().item()
        r["kl"] = F.kl_div(out.log_softmax(1), ref.log_softmax(1), log_target=True, reduction="batchmean").item()
    return r, out


def sp_gpt(W, X, sp): return gptq(W, X, None, sparsity=sp)
def rtn_absmax(W, X, b): return rtn(W, X, b, "absmax")
def gptq_absmax(W, X, b): return gptq(W, X, b, "absmax")
def w_fp4(W, X, b): return fp4(W)

RUNS = {"FP32 + BN": dict(bnre=True)}                                        # control: re-estimate BatchNorm on the untouched network
for b in (4, 3, 2):
    RUNS.update({f"W{b} RTN absmax": dict(wfun=rtn_absmax, wbits=b), f"W{b} RTN MSE": dict(wfun=rtn, wbits=b),
                 f"W{b} RTN MSE + BC": dict(wfun=rtn, wbits=b, bc=True), f"W{b} AWQ": dict(wfun=awq, wbits=b),
                 f"W{b} AWQ + BC": dict(wfun=awq, wbits=b, bc=True), f"W{b} GPTQ": dict(wfun=gptq, wbits=b),
                 f"W{b} GPTQ + BC": dict(wfun=gptq, wbits=b, bc=True), f"W{b} GPTQ + BN": dict(wfun=gptq, wbits=b, bnre=True)})
RUNS.update({
    "W8A8 INT8": dict(wfun=rtn, wbits=8, act="tensor", abits=8, bc=True),
    "W4A8 GPTQ": dict(wfun=gptq, wbits=4, act="tensor", abits=8, bc=True),
    "A4 static": dict(act="tensor", abits=4),
    "A4 + SmoothQuant": dict(wfun=rtn, wbits=8, act="tensor", abits=4, smooth=True),
    "A4 + Hadamard": dict(act="hadamard", abits=4),
    "A4 NVFP4-style": dict(act="fp4", abits=4),
    "W4A4 INT4 GPTQ": dict(wfun=gptq, wbits=4, act="tensor", abits=4, bc=True),
    "W4A4 NVFP4-style": dict(wfun=w_fp4, wbits=4, act="fp4", abits=4, bc=True),
})
for sp in (0.5, 0.7):
    RUNS.update({f"S{int(sp*100)} magnitude": dict(wfun=magnitude, wbits=sp), f"S{int(sp*100)} Wanda": dict(wfun=wanda, wbits=sp),
                 f"S{int(sp*100)} SparseGPT": dict(wfun=sp_gpt, wbits=sp), f"S{int(sp*100)} SparseGPT + BN": dict(wfun=sp_gpt, wbits=sp, bnre=True),
                 f"S{int(sp*100)} magnitude + BN": dict(wfun=magnitude, wbits=sp, bnre=True)})
for b in (4, 3):                                                             # slowest last: 600 gradient steps per layer
    RUNS[f"W{b} AdaRound + BC"] = dict(wfun=adaround, wbits=b, bc=True)


def main():
    import timm
    from timm.data import resolve_data_config, create_transform
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("weights"); ap.add_argument("images"); ap.add_argument("out")
    ap.add_argument("--eval", type=int, default=1000); ap.add_argument("--only", default=""); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(0)
    model = timm.create_model(a.model); model.load_state_dict(safe_load(a.weights)); model.eval()
    cfg = resolve_data_config({}, model=model); cfg["input_size"] = (3, 224, 224); tf = create_transform(**cfg); tag = f"{a.model}_{a.eval}"
    cx, _ = load(a.images, "train", 260, tf, f"{a.out}.{a.model}.calib.pt"); cx = cx[:256]
    ex, ey = load(a.images, "val", a.eval, tf, f"{a.out}.{tag}.val.pt")
    res = {"model": a.model, "n_eval": len(ex), "n_calib": len(cx), "layers": len(layers(model)), "depthwise": sum(is_dw(m) for _, m in layers(model)), "rows": {}}
    if os.path.exists(a.out):                                                # resume: keep the rows that are already measured
        res["rows"] = {k: v for k, v in json.load(open(a.out))["rows"].items() if k in RUNS}
    cap = capture_all(model, cx)
    fp, ref = evaluate(model, ex, ey); res["rows"]["FP32"] = fp; print(a.model, "FP32", fp, flush=True)
    for name, kw in RUNS.items():
        if name in res["rows"] or a.only and not any(o in name for o in a.only.split(",")): continue
        t = time.time(); r, _ = evaluate(compress(model, cx, cap, **kw), ex, ey, ref); r["sec"] = round(time.time() - t, 1)
        res["rows"][name] = r; print(f"{name:22s} top1 {r['top1']:5.1f}  agree {r['agree']:5.1f}  KL {r['kl']:.4f}  {r['sec']}s", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
