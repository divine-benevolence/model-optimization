---
title: "Technique Finder"
description: "Tell the selector what you have (model, hardware, data, starting point) and what you want (smaller, faster, cheaper, how much accuracy you can give up). It answers with a datatype to aim for, an ordered plan, a check to run before each next step, and alternatives."
wide: true
---

[← Back to Contents](./README.md)

# Technique Finder

<p class="hh-dek">Say what you have and what you want. The finder picks a datatype that your hardware runs natively, builds an ordered plan from the {{ site.data.techniques | size }} techniques of this atlas, tells you when to stop, and lists what else would fit. Nothing is sent anywhere, and your answers stay in this browser. Use “copy link” to share a plan.</p>

<div id="finder" class="finder wide"><noscript>The finder needs JavaScript. The same recipes are listed in Chapter 20, and the technique catalogue is in assets/data/techniques.json.</noscript></div>

## How it decides

1. **Datatype.** The target sets the menu: FP4 on Blackwell, FP8 on Hopper, INT8 on phone chips, W4A16 or W4A8 where memory is the limit, any width on an FPGA. Your bottleneck and tolerance pick from that menu. The reasons are on the [Datatype Map](datatypes.md).
2. **Plan.** For every pipeline stage it adds a technique only if your model needs it, your hardware can use it and your data allows it. No two steps do the same job, and steps marked *optional* are only for the case that the measurement before them fails.
3. **Ranked list.** Below the plan, every other technique that fits is scored by match (+3 model, +3 target, +1.5 if built for your hardware, +2.2 per matching goal), maturity (+0.6 per level), accuracy risk (−0.25 to −1.6 per level, depending on your tolerance) and cost (−0.35 per level).
4. **With more data or compute.** Methods that need more than you have are listed separately.

It is a rule-based guide and no substitute for a measurement. Sizes are computed from bits per weight, and speed is left to your profiler. The rules are readable: [mo-finder.js](https://github.com/divine-benevolence/model-optimization/blob/main/assets/js/mo-finder.js). Tests check every combination of model, target, goal, data and tolerance for steps that do not fit or that clash.

[← Back to Contents](./README.md)
