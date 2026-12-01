---
title: "Home"
description: "99 techniques for making neural networks smaller, faster and cheaper — each explained, drawn as pseudocode, coded, and placed in a stack. Number formats to NVFP4, GPTQ to QAD, 2:4 sparsity to dataflow hardware. Edition of November 2026."
website: https://divine-benevolence.github.io/model-optimization/
---

# Model Optimization — The Field Atlas

<div class="home-hero">
<div class="hh-left">
<div class="hh-kicker">A field atlas · <b>edition of November 2026</b></div>
<h1 class="hh-title">Model<br>Optimi<span class="hl">z</span>ation</h1>
<p class="hh-dek">Ninety-nine ways to make a trained network smaller, faster and cheaper to run — from the number formats underneath to the compiler and the silicon on top. Every technique is explained from first principles, drawn as step-through pseudocode, written as code that has been run, and placed in a stack with the techniques it combines with.</p>
<div class="hh-cta">
<a class="primary" href="01_landscape.html">Start reading →</a>
<a href="finder.html">Find my next technique</a>
<a href="atlas.html">The Table of 99</a>
</div>
<div class="hh-stats">
<div class="hh-stat"><b>99</b><span>techniques</span></div>
<div class="hh-stat"><b>22</b><span>chapters</span></div>
<div class="hh-stat"><b>14</b><span>ordered recipes</span></div>
<div class="hh-stat"><b>11</b><span>live labs</span></div>
</div>
</div>
<div class="hero-q" id="heroQ">
<div class="hq-top"><span>fig 0 · quantizing a signal</span><b id="hqBits">4-bit · 16 levels</b></div>
<div class="hq-fig" id="hqFig"><noscript>A smooth curve and its 4-bit staircase approximation. Enable JavaScript to change the bit-width.</noscript></div>
<div class="hq-ctl"><label for="hqRange">bits</label><input type="range" id="hqRange" min="1" max="8" value="4" step="1" aria-label="Bit-width"><span id="hqVal">4</span></div>
<div class="hq-read"><span>levels <b id="hqLv">16</b></span><span>SQNR <b id="hqSq">–</b></span><span>rule of thumb <b id="hqRt">6.02·b + 1.76 dB</b></span></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="three-ways-in">Three ways in</h2><p>read it as a course, ask it a question, or look a technique up</p></div>
<div class="ways">
<a class="way" href="01_landscape.html"><span class="wk">Read</span><b>A course in 22 chapters</b>Seven parts, from what a bit costs to how stacks are shipped. Each chapter tracks your reading on this device — the contents is a register file of read bits, and you can reset it any time.<span class="wgo">Chapter 1 — The Optimization Landscape →</span></a>
<a class="way" href="finder.html"><span class="wk">Find</span><b>The Technique Finder</b>Tell it your model, your hardware, your bottleneck and what data you have. It answers with an ordered recipe, a ranked shortlist and the traps to avoid on that target.<span class="wgo">Open the finder →</span></a>
<a class="way" href="atlas.html"><span class="wk">Look up</span><b>The Table of 99</b>Every technique as a tile: what it needs, what it costs, what it buys, what it stacks with. Filter by “no data”, “LLM”, “edge”, “production-ready” — or build a stack and check its order.<span class="wgo">Open the Table →</span></a>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="the-table">The Table of Techniques</h2><p>columns are families · colour is the kind of change · click a tile to open its spec · ■ marks chapters you have read</p></div>
{% include ptable.html %}
</div>

<div class="hs">
<div class="hs-head"><h2 id="the-course">The course</h2><p>four cells per chapter fill as you read · reset from the contents or the appearance menu</p></div>
<div class="curr">
{%- assign hexd = "0123456789ABCDEF" -%}{%- assign open = false -%}
{%- for item in site.navigation -%}
{%- if item.url == "" -%}
{%- if open %}</ol></div>{% endif -%}{%- assign open = true %}
<div class="cpart"><div class="cpart-h"><b>{{ item.title | split: " · " | first }}</b><span>{{ item.title | split: " · " | last }}</span></div><ol>
{%- elsif item.url != "/" -%}
{%- assign inum = item.n | plus: 0 -%}
<li><a href="{{ item.url | relative_url }}" data-path="{{ item.url }}"><span class="rf-addr">{% if inum > 0 %}{% assign hi = inum | divided_by: 16 %}{% assign lo = inum | modulo: 16 %}{{ hexd | slice: hi }}{{ hexd | slice: lo }}{% else %}{{ item.n }}{% endif %}</span><span class="ct-t">{{ item.title }}</span>{% if inum > 0 %}<span class="rf-meter" aria-hidden="true"><i></i><i></i><i></i><i></i></span>{% endif %}</a></li>
{%- endif -%}
{%- endfor %}
</ol></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="what-changed-in-2026">What changed in 2025–26</h2><p>the shifts this edition is built around</p></div>
<div class="cards">
<div class="card c1"><span class="k">formats</span><h4>4-bit floating point won the datacenter</h4><p>NVFP4 (E2M1 with an FP8 scale per 16 values) on Blackwell made W4A4 a production format. Its fine block scale removes much of the outlier problem that INT4 needed rotations for. <a href="08_outliers_and_w4a4.html">Ch 8</a></p></div>
<div class="card c2"><span class="k">recovery</span><h4>Distil, don’t fine-tune</h4><p>Quantization-aware distillation — KL to the frozen BF16 teacher — recovers NVFP4 models to near-BF16 even after SFT and RL, where task-loss QAT struggles. <a href="11_distillation.html">Ch 11</a></p></div>
<div class="card c3"><span class="k">MoE</span><h4>Prune experts, not weights</h4><p>Router-weighted expert pruning (REAP) removes up to half of a MoE’s experts one-shot, then the survivors quantize like any dense layer. <a href="14_pruning.html">Ch 14</a></p></div>
<div class="card c4"><span class="k">bits</span><h4>Below 3 bits, QAT and vectors</h4><p>ParetoQ mapped the 1–4-bit frontier; trellis and lattice codebooks (QTIP, EXL3) own 2–3 bpw post-training; Matryoshka nesting puts many precisions in one checkpoint. <a href="05_arbitrary_bitwidth.html">Ch 5</a></p></div>
<div class="card c5"><span class="k">latency</span><h4>Speculation is standard</h4><p>EAGLE-3 drafters ship in every major server; they compose with every quantization in this atlas — train the drafter against the quantized target. <a href="17_dynamic_inference.html">Ch 17</a></p></div>
<div class="card c6"><span class="k">hardware</span><h4>Dataflow is back</h4><p>Wafer-scale and streaming fabrics, plus FPGAs at the edge, reward a different optimization style: per-layer widths, balanced pipeline stages, weights that never leave the chip. <a href="19_dataflow_vs_npu.html">Ch 19</a></p></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="for-agents">For agents and tools</h2><p>the same knowledge, machine-readable</p></div>
<div class="agentbox">
<div>
<p>If you are an agent choosing the next optimization for a model, start at <a href="llms.txt"><code>llms.txt</code></a>: it lists every chapter and technique and gives a five-step procedure for picking one. The full catalogue is <a href="assets/data/techniques.json"><code>assets/data/techniques.json</code></a> — 99 records with the data each technique needs, its cost, accuracy risk, hardware fit, pipeline stage, what it stacks with and clashes with, and a link to the chapter section with pseudocode and code. The fourteen ordered recipes are in the same file.</p>
<p>Records are hand-curated and dated to the edition. Numbers marked “reported” are the authors’ own; numbers in chapters without that word were computed here, with the code shown.</p>
</div>
<div markdown="1">

```python
import json, urllib.request
url = "https://divine-benevolence.github.io/model-optimization/assets/data/techniques.json"
cat = json.load(urllib.request.urlopen(url))
# techniques that need no data and run on a mobile NPU, in pipeline order
pick = [t for t in cat["techniques"]
        if t["needs"] in ("none", "calib")
        and ({"mobile", "any"} & set(t["targets"]))]
for t in sorted(pick, key=lambda t: t["stage"]):
    print(t["stage_name"], "·", t["name"])
```

</div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="companions">Companion guides</h2><p>chapters link to these where they go deeper</p></div>
<div class="rel-grid">
{%- assign picks = "langmod,langmod-qtech,langmod-dtypes,chips,quantization,inference,weight-analysis,nvidia" | split: "," -%}
{%- for p in picks -%}{%- assign g = site.data.related[p] %}
<a class="rel-card" href="{{ g.url }}" rel="noopener"><span class="rel-k">{% if g.site %}guide{% else %}repository{% endif %}</span><span class="rel-n">{{ g.name }}</span><span class="rel-d">{{ g.about }}</span><span class="rel-u">{{ g.url | remove: "https://" }} ↗</span></a>
{%- endfor %}
</div>
</div>
