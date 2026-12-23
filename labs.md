---
title: "The Bench (labs)"
description: "All 25 interactive labs in one place: decode roofline, number-format explorer, granularity, effective bits, calibration bench, bit packer, RTN vs GPTQ, Hadamard vs outliers, temperature and dark knowledge, sparsity patterns, and dataflow vs NPU scheduling."
wide: true
---

[← Back to Contents](./README.md)

# The Bench

<p class="hh-dek">{{ site.data.labs | size }} instruments, each a small, exact model of one idea from the atlas. Their arithmetic lives in pure functions in <code>assets/js/mo-labs.js</code> and <code>mo-labs2.js</code>, tested against the numbers printed in the chapters by <code>tools/test_labs.js</code>. Each lab also appears in its chapter, next to the text that explains it.</p>

<div class="cards">
{%- for lab in site.data.labs %}
<a class="card way" href="#lab-{{ lab.name }}"><span class="wk">{{ lab.kind }}</span><b>{{ lab.title }}</b>{{ lab.desc }}<span class="wgo">from {{ lab.ch | split: "_" | first | prepend: "Chapter " }} ↓</span></a>
{%- endfor %}
</div>

{% for lab in site.data.labs %}
<div class="lab" data-lab="{{ lab.name }}" id="lab-{{ lab.name }}"><noscript>{{ lab.desc }}</noscript></div>
{% endfor %}
