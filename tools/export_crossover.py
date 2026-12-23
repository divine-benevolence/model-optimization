#!/usr/bin/env python3
"""Turn the JSON files written by tools/crossover_bench.py into _data/crossover.yml and into the
numbers of one Big Picture scene (assets/js/mo-bigpic.js, between the /*CX*/ marks).

    python3 tools/export_crossover.py resnet18.json mobilenetv2.json resnet50.json
"""
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {"resnet18": "ResNet-18", "resnet50": "ResNet-50", "mobilenetv2": "MobileNetV2"}
LABEL = [("RTN absmax", "nearest rounding, absmax scale"), ("RTN MSE", "nearest rounding, MSE scale"), ("+ BC", "+ bias correction"),
         ("+ BN", "+ BatchNorm re-estimation"), ("magnitude", "magnitude")]
slug = lambda k: re.sub(r"[^a-z0-9]+", "-", k.lower()).strip("-")


def label(k):
    for a, b in LABEL: k = k.replace(a, b)
    return re.sub(r"^S(\d\d) ", r"\1 % sparse, ", k)


nets, labels = {}, {}
for path in sys.argv[1:]:
    key = os.path.basename(path).split(".")[0]; d = json.load(open(path))
    for k in d["rows"]: labels[slug(k)] = label(k)
    nets[key] = {"name": NAMES[key], "images": d["n_eval"], "calib": d["n_calib"], "layers": d["layers"], "depthwise": d["depthwise"],
                 "rows": {slug(k): {m: round(v[m], 3 if m == "kl" else 1) for m in ("top1", "agree", "kl") if m in v} for k, v in d["rows"].items()}}
out = ["# Written by tools/export_crossover.py from tools/crossover_bench.py. Do not edit by hand.", "labels:"]
out += [f"  {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in labels.items()]
for n, d in nets.items():
    out += [f"{n}:"] + [f"  {k}: {json.dumps(v)}" for k, v in d.items() if k != "rows"] + ["  rows:"]
    out += ["    " + k + ": { " + ", ".join(f"{m}: {x}" for m, x in v.items()) + " }" for k, v in d["rows"].items()]
open(os.path.join(ROOT, "_data", "crossover.yml"), "w").write("\n".join(out) + "\n")

pick = {"rtn": "w4-rtn-mse", "bc": "w4-rtn-mse-bc", "gptq": "w4-gptq", "gptqbc": "w4-gptq-bc"}
cx = {n: {k: nets[n]["rows"][r]["agree"] for k, r in pick.items()} for n in ("resnet18", "mobilenetv2")}
p = os.path.join(ROOT, "assets", "js", "mo-bigpic.js"); s = open(p).read()
open(p, "w").write(re.sub(r"/\*CX\*/.*?/\*CX\*/", lambda m: "/*CX*/" + json.dumps(cx) + "/*CX*/", s, flags=re.S))
print("rows:", {n: len(d["rows"]) for n, d in nets.items()})
