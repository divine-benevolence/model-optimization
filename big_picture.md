---
title: "The Big Picture"
description: "Model optimization in one scroll: 25 animated scenes from “what does a model cost?” through bits, sparsity, shapes and the CNN–LLM family tree to a finished deployment, each linked to the chapter that teaches it."
wide: true
scripts: [mo-bigpic.js, mo-scrolly.js]
---

[← Back to Contents](./README.md)

# The Big Picture

<div class="bp-intro">
<p class="hh-dek">A trained network can almost always be made smaller and faster. The difficulty is knowing which of 120 techniques to reach for, and in what order. This page connects them into one story: find what is slow, choose a lever, apply it, win the accuracy back, and check.</p>
<p>Scroll slowly. The stage redraws itself as each card reaches the middle of the screen. Words in <b>bold</b> are new; each one comes back in its chapter and in the <a href="glossary.html">glossary</a>. If you would rather get an answer straight away, the <a href="finder.html">selector</a> turns what you have and what you want into an ordered plan.</p>
</div>

{% assign bp = site.data.bigpic -%}
<div class="scrolly">
<div class="sc-stage">
<div class="sc-top"><span class="sc-act">Act I · {{ bp.acts[0].title }}</span><span class="sc-num">scene 1 / {{ bp.scenes | size }}</span><span class="sc-scale"></span></div>
<div class="sc-title" aria-live="polite">{{ bp.scenes[0].h }}</div>
<div class="sc-view"><div class="sc-noscript">The stage needs JavaScript. The cards still tell the whole story in words.</div></div>
<div class="sc-strip" role="group" aria-label="Jump to a scene"></div>
<div class="sc-legend" aria-hidden="true"></div>
</div>
<div class="sc-steps">
{%- for sc in bp.scenes -%}
{%- for a in bp.acts -%}{%- if a.from == sc.id %}
<div class="sc-act-h"><h2 id="act-{{ forloop.index }}">Act {{ a.n }} · {{ a.title }}</h2><p>{{ a.dek }}</p></div>
{%- endif -%}{%- endfor %}
<section class="sc-step" data-scene="{{ sc.id }}" id="scene-{{ sc.id }}"><div class="sc-card"><span class="sc-k">{{ forloop.index }} · {{ sc.k }}</span><h3>{{ sc.h }}</h3>
{%- for para in sc.p %}<p>{{ para }}</p>{% endfor -%}
<div class="sc-new">{% for t in sc.new %}<span>{{ t }}</span>{% endfor %}</div>
{%- for g in sc.go -%}{%- assign u = "/" | append: g -%}{%- assign nv = site.navigation | where: "url", u | first -%}{%- assign num = nv.n | plus: 0 -%}
<a class="sc-go" href="{{ g }}.html">{% if num > 0 %}Chapter {{ num }} · {% endif %}{{ nv.title }} →</a>{% unless forloop.last %}<br>{% endunless %}
{%- endfor -%}
</div></section>
{%- endfor %}
</div>
</div>

## The atlas on one map

Eight parts and a set of instruments. The stage above walked through them in order; here is where each one lives.

<div class="bp-map">
{%- assign open = false -%}{%- assign k = 0 -%}
{%- for item in site.navigation -%}
{%- if item.url == "" -%}
{%- if open %}</ol></div>{% endif -%}{%- assign open = true -%}
{%- assign key = item.title | split: " · " | first -%}{%- assign k = k | modulo: 6 | plus: 1 %}
<div class="bp-part c{{ k }}"><span class="k">{% if item.title contains " · " %}part {{ key }}{% else %}look it up{% endif %}</span><b>{{ item.title | split: " · " | last }}</b>{{ bp.parts[key] }}<ol>
{%- elsif open -%}
<li><a href="{{ item.url | remove_first: '/' }}.html" title="{{ item.title }}">{% assign inum = item.n | plus: 0 %}{% if inum > 0 %}{{ inum }} · {% endif %}{{ item.title }}</a></li>
{%- endif -%}
{%- endfor %}</ol></div>
</div>

## The whole field in ten sentences

1. Find out whether memory, math or energy limits you, because a technique that moves the wrong one does nothing. ([Ch 1](01_landscape.md))
2. Use the smallest datatype your chip can multiply natively, and read W4A16 as “4-bit weights, 16-bit activations”. ([Datatype Map](datatypes.md))
3. Quantizing is rounding to a grid, and the first decision is where to clip it. ([Ch 3](03_quantization_fundamentals.md), [Ch 4](04_calibration.md))
4. The nearest grid point is not the best one: GPTQ and AdaRound choose roundings whose errors cancel. ([Ch 6](06_classic_ptq.md), [Ch 7](07_llm_weight_only.md))
5. When one value is far larger than the rest, move it, spread it or contain it, but do only one of these. ([Ch 8](08_outliers_and_w4a4.md))
6. Zeros only save time in patterns the hardware can skip, and removing whole channels works everywhere. ([Ch 13](13_sparsity.md), [Ch 14](14_pruning.md))
7. The original model is the best teacher for its own compressed copy. ([Ch 11](11_distillation.md))
8. A convolution is a linear layer on patches, so most LLM weight methods run on CNNs. ([Ch 23](23_cross_over.md))
9. Shrink, recover, prepare, quantize, compile, in that order. ([Ch 20](20_stacking.md))
10. Compare with the original after every step, and stop as soon as you are within budget. ([Ch 22](22_evaluation_debugging.md))

[← Back to Contents](./README.md)
