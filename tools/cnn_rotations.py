"""Rotations on MobileNetV2: which ones fold into the weights, which need an extra operation, and do they help at 4 bits?

A rotation can be folded only between two layers with nothing nonlinear in between. In MobileNetV2 that is the linear
bottleneck: projection convolution -> (add) -> expansion convolution. Everywhere else a ReLU6 sits in the way.

  python tools/cnn_rotations.py WEIGHTS.pth IMAGENETTE_DIR OUT.json [--rows a,b] [--threads N]
The image cache of crossover_bench.py is reused when --cache points to it.
"""
import argparse, copy, json, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crossover_bench import ActQ, had, signs, layers, is_dw, load, evaluate, safe_load


def fold_bn(conv, bn):
    g = bn.weight / (bn.running_var + bn.eps).sqrt()
    b = (conv.bias if conv.bias is not None else 0) - bn.running_mean
    conv.weight.data = conv.weight * g[:, None, None, None]; conv.bias = nn.Parameter(b * g + bn.bias)


def streams(m):
    """Groups of convolutions that write to, and read from, one linear bottleneck stream (a stage with shortcuts)."""
    out, cur = [], None
    for b in [b for s in m.blocks for b in s]:
        inv = hasattr(b, "conv_pwl")
        if inv: cur["read"].append(b.conv_pw)
        if not (inv and b.has_skip): cur = {"write": [], "read": []}; out.append(cur)
        cur["write"].append((b.conv_pwl, b.bn3) if inv else (b.conv_pw, b.bn2))
    cur["read"].append(m.conv_head)
    return out


def rand_had(d, seed):
    g = torch.Generator().manual_seed(seed)
    return had((torch.eye(d) * (2. * torch.randint(0, 2, (d,), generator=g) - 1))[torch.randperm(d, generator=g)])


@torch.no_grad()
def fold(m, Qs):
    """Rotate every bottleneck stream. Only weights and biases change; the graph stays the same."""
    for s, Q in zip(streams(m), Qs):
        for conv, bn in s["write"]:
            fold_bn(conv, bn); bn.reset_running_stats(); bn.weight.data.fill_(1.); bn.bias.data.zero_(); bn.eps = 0.
            conv.weight.data = torch.einsum("oc,cikl->oikl", Q, conv.weight); conv.bias.data = Q @ conv.bias
        for conv in s["read"]: conv.weight.data = torch.einsum("oikl,ci->ockl", conv.weight, Q)
    return m


@torch.no_grad()
def sample(m, x, per=40):
    """Per convolution or linear layer: input vectors from random positions, shape (positions, channels)."""
    got, hs = {}, []; torch.manual_seed(0)
    for n, l in layers(m):
        def hook(_, i, n=n):
            v = i[0]; v = v.flatten(2).transpose(1, 2) if v.dim() == 4 else v[:, None]
            k = min(per, v.shape[1]); got.setdefault(n, []).append(v[:, torch.randperm(v.shape[1])[:k]].flatten(0, 1).clone())
        hs.append(l.register_forward_pre_hook(hook))
    for i in range(0, len(x), 64): m(x[i:i + 64])
    for h in hs: h.remove()
    return {n: torch.cat(v) for n, v in got.items()}


def learn(x, Ws, Q0, bits, iters=400):
    """SpinQuant-style: gradient descent on an orthogonal matrix, here against the output error of the layers that read the stream."""
    d = x.shape[1]; A = torch.zeros(d, d, requires_grad=True); n = 2 ** bits - 1; W = torch.cat([w.flatten(1) for w in Ws])
    with torch.no_grad(): a = ActQ(bits, x @ Q0.T, "tensor", None)
    s = torch.tensor(float(a.s)).log().requires_grad_(True); z = torch.tensor(float(a.z), requires_grad=True)
    opt = torch.optim.Adam([{"params": [A], "lr": 3e-3}, {"params": [s, z], "lr": 3e-3}]); ste = lambda v: v + (v.round() - v).detach()
    ref = (x @ W.T).pow(2).mean(); hist = []
    for t in range(iters):
        xb = x[torch.randint(0, len(x), (2048,))]; Q = torch.matrix_exp(A - A.T) @ Q0; y = xb @ Q.T; zz = ste(z)
        q = (torch.clamp(ste(y / s.exp()) + zz, 0, n) - zz) * s.exp()
        loss = ((q - y) @ Q @ W.T).pow(2).mean() / ref; opt.zero_grad(); loss.backward(); opt.step(); hist.append(loss.item())
    return (torch.matrix_exp(A - A.T) @ Q0).detach(), sum(hist[:20]) / 20, sum(hist[-20:]) / 20


@torch.no_grad()
def quantize(m, x, bits, where, online=()):
    """4-bit inputs. `where`: which layers. `online`: layers whose input gets an extra rotation before the quantizer."""
    m = copy.deepcopy(m); L = layers(m); cap = sample(m, x); torch.manual_seed(0); k = 0
    for i, (n, l) in enumerate(L):
        edge = i in (0, len(L) - 1)
        if not where(n, l) and not edge: continue
        on = n in online and not edge; k += on
        l.register_forward_pre_hook(ActQ(8 if edge else bits, cap[n], "hadamard" if on else "tensor", None))
    return m, k


def main():
    import timm
    from timm.data import resolve_data_config, create_transform
    ap = argparse.ArgumentParser(); ap.add_argument("weights"); ap.add_argument("images"); ap.add_argument("out")
    ap.add_argument("--cache", default=""); ap.add_argument("--rows", default=""); ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(0)
    fp = timm.create_model("mobilenetv2_100"); fp.load_state_dict(safe_load(a.weights)); fp.eval()
    cfg = resolve_data_config({}, model=fp); cfg["input_size"] = (3, 224, 224); tf = create_transform(**cfg); c = a.cache or a.out
    cx = load(a.images, "train", 260, tf, f"{c}.mobilenetv2_100.calib.pt")[0][:256]; ex, ey = load(a.images, "val", 1000, tf, f"{c}.mobilenetv2_100_1000.val.pt")
    S = streams(fp); dims = [s["write"][0][0].out_channels for s in S]; names = {m: n for n, m in fp.named_modules()}
    read = {names[c] for s in S for c in s["read"]}; proj = {names[w[0]] for s in S for w in s["write"]}; dw = {n for n, l in layers(fp) if is_dw(l)}
    ops = lambda m: sum(1 for x in m.modules() if not list(x.children()) and not isinstance(x, nn.Identity))
    res = {"streams": dims, "readers": len(read), "projections": len(proj), "depthwise": len(dw), "rows": {}}
    had_m = fold(copy.deepcopy(fp), [rand_had(d, 0) for d in dims])
    with torch.no_grad(): u, v = fp(ex[:32]), had_m(ex[:32])
    res["fold_error"] = ((u - v).abs().max() / u.abs().max()).item(); res["ops"] = [ops(fp), ops(had_m)]
    print("streams", dims, "| modules", res["ops"], "| relative change of the logits", res["fold_error"], flush=True)
    cap = sample(fp, cx); lrn, ll = [], []
    for s, d in zip(S, dims):
        x = torch.cat([cap[names[r]] for r in s["read"]]); Q, l0, l1 = learn(x, [r.weight.data for r in s["read"]], rand_had(d, 0), 4); lrn.append(Q); ll.append((round(l0, 4), round(l1, 4)))
    print("learned rotation, reader output error before and after", ll, flush=True); res["learn"] = ll
    lm = fold(copy.deepcopy(fp), lrn)
    every, bott = (lambda n, l: True), (lambda n, l: n in read)
    R = {"bottleneck A4, plain": (fp, bott, ()), "bottleneck A4, folded Hadamard": (had_m, bott, ()), "bottleneck A4, folded learned": (lm, bott, ()),
         "bottleneck A4, folded Hadamard, seed 1": (1, bott, ()), "bottleneck A4, folded Hadamard, seed 2": (2, bott, ()),
         "all A4, plain": (fp, every, ()), "all A4, folded Hadamard": (had_m, every, ()), "all A4, folded learned": (lm, every, ()),
         "all A4, folded learned + online before projections": (lm, every, proj), "all A4, online before depthwise": (fp, every, dw), "all A4, online before projections": (fp, every, proj)}
    with torch.no_grad(): _, ref = evaluate(fp, ex, ey)
    for k, (m, w, on) in R.items():
        if a.rows and not any(r in k for r in a.rows.split("|")): continue
        t = time.time(); m = fold(copy.deepcopy(fp), [rand_had(d, m) for d in dims]) if isinstance(m, int) else m
        q, extra = quantize(m, cx, 4, w, on)
        with torch.no_grad(): r, _ = evaluate(q, ex, ey, ref)
        r["extra_ops"] = extra * (2 if on is dw else 1); res["rows"][k] = r
        print(f"{k:52s} top1 {r['top1']:5.1f}  agree {r['agree']:5.1f}  extra ops {r['extra_ops']:2d}  {time.time() - t:.0f}s", flush=True); json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__": main()
