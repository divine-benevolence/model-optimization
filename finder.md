---
title: "Technique Finder"
description: "Answer five questions — model, hardware, bottleneck, budget, accuracy tolerance — and get an ordered recipe, a ranked shortlist of techniques with reasons, target-specific warnings, and what you could do with more data or compute."
wide: true
---

[← Back to Contents](./README.md)

# Technique Finder

<p class="hh-dek">Five questions. The finder filters all 99 techniques by your model and target, ranks them by how well they hit your bottleneck at your accuracy tolerance and budget, proposes the closest of the fourteen ordered recipes, and warns about traps specific to your hardware. Your answers are remembered in this browser. The logic is in the open: <code>assets/js/mo-atlas.js</code>, using the fields of <a href="assets/data/techniques.json">techniques.json</a>.</p>

<div id="finder" class="wide"><noscript>The finder needs JavaScript. The same recipes are listed in Chapter 20, and the technique catalogue is in assets/data/techniques.json.</noscript></div>

<div class="callout note"><span class="ct">How the ranking works</span>
<p>A technique is a candidate only if its model types and targets include yours (or “any”) and it addresses at least one selected bottleneck. Candidates are scored by match strength (+3 model, +3 target, +1.5 more if the technique is built specifically for your hardware, +2.2 per matching goal), maturity (+0.6 per level), accuracy risk (−0.25 to −1.6 per level depending on your tolerance) and cost (−0.35 per level). Techniques that need more data or compute than you selected are listed separately rather than dropped. Recipes are proposed when every condition they declare matches your answers.</p>
</div>
