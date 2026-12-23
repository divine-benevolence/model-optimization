---
title: "The Table of Techniques"
description: "Every model-optimization technique in this atlas as one tile — filter by data needed, model type, hardware target, maturity and risk; open any tile for its spec card, chapter link and source; add techniques to the stack builder."
wide: true
---

[← Back to Contents](./README.md)

# The Table of Techniques

<p class="hh-dek">Sixteen families in five colours — quantize, train-aware, sparsify &amp; prune, restructure, compile &amp; map. Each tile is a technique with its number, symbol and year; hover to see the datatype it was designed for. Filter to what you can afford and where you will run; click a tile for its spec card, then read the section or add it to your stack. Below the Table sit the substrate it is built from: number formats and quantization schemes.</p>

<div class="pt-tools" id="ptTools">
<input type="search" placeholder="search the Table: gptq, rotation, FPGA, torchao…" aria-label="Search the Table">
<button class="pill" type="button" data-f="needs:none" aria-pressed="false">needs no data</button>
<button class="pill" type="button" data-f="needs:calib" aria-pressed="false">calibration only</button>
<button class="pill" type="button" data-f="mat:3" aria-pressed="false">production-ready</button>
<button class="pill" type="button" data-f="risk:1" aria-pressed="false">low risk</button>
<button class="pill" type="button" data-f="model:llm" aria-pressed="false">LLM</button>
<button class="pill" type="button" data-f="model:moe" aria-pressed="false">MoE</button>
<button class="pill" type="button" data-f="model:cnn" aria-pressed="false">CNN</button>
<button class="pill" type="button" data-f="model:vit" aria-pressed="false">ViT</button>
<button class="pill" type="button" data-f="model:diff" aria-pressed="false">diffusion</button>
<button class="pill" type="button" data-f="target:blackwell" aria-pressed="false">Blackwell</button>
<button class="pill" type="button" data-f="target:hopper" aria-pressed="false">Hopper</button>
<button class="pill" type="button" data-f="target:cpu" aria-pressed="false">CPU</button>
<button class="pill" type="button" data-f="target:mobile" aria-pressed="false">mobile NPU</button>
<button class="pill" type="button" data-f="target:mcu" aria-pressed="false">MCU</button>
<button class="pill" type="button" data-f="target:fpga" aria-pressed="false">FPGA</button>
<span class="pt-sep" aria-hidden="true"></span>
<button class="pill" type="button" data-f="dt:w8a8" aria-pressed="false">INT8 W8A8</button>
<button class="pill" type="button" data-f="dt:fp8" aria-pressed="false">FP8</button>
<button class="pill" type="button" data-f="dt:w4a16" aria-pressed="false">W4A16</button>
<button class="pill" type="button" data-f="dt:w4a8" aria-pressed="false">W4A8</button>
<button class="pill" type="button" data-f="dt:w4a4" aria-pressed="false">INT4 W4A4</button>
<button class="pill" type="button" data-f="dt:fp4" aria-pressed="false">FP4 W4A4</button>
<button class="pill" type="button" data-f="dt:w3" aria-pressed="false">3 bits and below</button>
<button class="pill" type="button" data-f="cross:1" aria-pressed="false">crosses CNN ⇄ LLM</button>
<span class="lab-note" id="ptCount">{{ site.data.techniques | size }} of {{ site.data.techniques | size }} shown</span>
</div>

{% include ptable.html %}

<div class="pt-detail" id="ptDetail" aria-live="polite"><noscript>Each tile links to the technique’s spec card in its chapter.</noscript></div>

<div class="hs">
<div class="hs-head"><h2 id="reading-a-tile">Reading a tile and a spec card</h2><p>the same fields are in techniques.json for agents</p></div>
<div class="cards">
<div class="card c1"><span class="k">tile</span><h4>Number · symbol · year</h4><p>Numbers run through the families in pipeline order. The two-letter symbol is unique. A small square in the corner means you have read the chapter that covers it; a violet underline means it is in your stack.</p></div>
<div class="card c2"><span class="k">needs · cost</span><h4>What you must have</h4><p>No data, a calibration set, fine-tuning data and GPUs, or a training run — and how long it takes, as a 4-cell meter from seconds to pre-training scale.</p></div>
<div class="card c3"><span class="k">datatype · crosses over</span><h4>What it was designed for</h4><p>The weight and activation widths its authors targeted, such as W4A16 for GPTQ, then where else it is used, and what happens when you take it from LLMs to CNNs or back. See the <a href="datatypes.html">Datatype Map</a>.</p></div>
<div class="card c4"><span class="k">buys · risk</span><h4>What you get, what it may cost</h4><p>The typical gain, with “reported” marking authors’ own numbers, and the accuracy risk when used as intended.</p></div>
<div class="card c6"><span class="k">stacks · clashes · stage</span><h4>Where it fits</h4><p>Which techniques it composes with or clashes with, and its pipeline stage — the order the <a href="20_stacking.html">stack builder</a> uses.</p></div>
</div>
</div>
