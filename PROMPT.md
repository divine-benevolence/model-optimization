# Authoring Spec — Model Optimization Field Atlas

How the atlas is written and built, so new chapters and edits stay consistent. Not published (`_config.yml` excludes it).

## Audience and promise

- Readers: ML engineers and researchers choosing the next optimization for a model — and agents doing the same on their behalf.
- Every technique gets four artefacts: a **spec card** (from `_data/techniques.yml`), an **algorithm plate** (step-through pseudocode), **code that has been run**, and a place in a **stack** (recipes, stack builder).
- Plain, direct prose. Numbers over adjectives. Name the model, format, hardware and date whenever you quote a figure; write “(reported)” for numbers taken from a paper rather than computed here.

## Accuracy rules

1. **Compute, do not recall.** Bits per weight, memory, FLOPs, cache sizes and speed bounds are computed in a code block or a lab, with assumptions written in the code.
2. **Run every code block.** A ```` ```python ```` block followed by a ```` ```text ```` block is executed by `tools/run_snippets.py`, which writes the real output. Blocks that need a GPU, a model download or a vendor SDK start with `# no-run`.
3. **Prose follows the output.** If a result contradicts the draft text, change the text.
4. **Dense throughput only**, dated hardware facts (“as of December 2026”), primary sources with arXiv IDs checked against titles; every chapter ends with a References table.
5. **Labs and text agree.** Pure functions in `assets/js/mo-labs.js`, `assets/js/mo-labs2.js` and `assets/js/mo-atlas.js` are checked by `tools/test_labs.js` against the numbers printed in chapters.

## Chapter skeleton

```
---
title: "Title"
description: "One or two sentences for search and social cards."
techniques: [ids from _data/techniques.yml]
related:
  - { id: <key in _data/related.yml>, why: "What the reader finds there." }
---

[← Back to Contents](./README.md)

# Title

> **The one-sentence version:** …                 rendered as the dek

## Sections                                          h2s are numbered §01, §02 … with an 8-bit section index
{% include spec.html id="gptq" %}                    one spec card per technique, anchor #t-<id>
<figure class="algo" data-fig="gptq">…</figure>      algorithm plate (optional data-fig syncs a figure)
```python … ``` + ```text … ```                       executed code and its output
<div class="lab" data-lab="NAME" id="lab-NAME">      a lab

<div class="callout ponder"> … </div>                one open question per chapter
## Key Takeaways
## Check Yourself                                    4–6 <details class="check">
## References                                        | Source | Author / Org, Year | Link | What this chapter takes from it |
```

## Components

| Component | Markup |
|---|---|
| Spec card | `{% include spec.html id="<technique id>" %}` |
| Recipe | `{% include recipe.html id="<recipe id>" %}` (from `_data/recipes.yml`) |
| Algorithm plate | `<figure class="algo" data-fig="NAME" data-intro="…"><figcaption><span class="algo-no">Algorithm</span><span class="algo-title">…</span></figcaption><div class="algo-body"><div class="algo-code"><div class="algo-sig"><b>in</b>…</div><ol class="algo-lines"><li data-s="0" data-note="…">…</li>…</ol></div><div class="algo-note"><div class="algo-fig"></div></div></div></figure>` — indent with `class="i1".."i4"`; `data-s` is the figure state for that line |
| Algorithm figures | `gptq sparsegpt smooth awq adaround cle wanda rotate ste lora tome spec fold` in `assets/js/mo-figs.js` |
| Plates | `<figure class="plate"><div class="fig" data-fig="NAME"></div><figcaption>…</figcaption></figure>` — figures: `affine gran mxblock systolic archs stages` |
| Sidenote | `<aside class="side"><span class="sk">label</span>…</aside>` — floats into the margin on wide screens |
| Callouts | `<div class="callout note|pitfall|practice|trend|hw|stack|ponder"><span class="ct">Label</span>…</div>` |
| Cards / flows / facts | `.cards > .card.c1..c6`, `.flow > .fn + .fa`, `.facts` |
| Bit fields | `.bitrow > .bn + .bits > i.s|e|m|x|v` |
| Checks | `<details class="check"><summary>Q</summary><p>A</p></details>` |

No inline `style=""` in content. Raw HTML blocks must not contain blank lines. Use `.html` links inside raw HTML.

## Data

- `_data/techniques.yml` — the techniques (fields documented at the top of the file). Adding one means renumbering `n` in family order and updating the count in `tools/test_labs.js`, `.github/workflows/check.yml`, `_config.yml` and `README.md`. Every record needs `design` (the datatype it was designed for) and `dt` (filter tags); add `cross` when it travels between CNNs and LLMs, and `ops` when it transforms activations (say whether operations remain in the exported graph).
- `_data/bigpic.yml` — the words of `big_picture.md`; the drawings are in `assets/js/mo-bigpic.js`, one scene per id.
- `_data/crossover.yml` — written by `tools/export_crossover.py` from the JSON of `tools/crossover_bench.py`. Show it with `{% include xres.html rows="…" cap="…" %}`. Never type these numbers by hand.
- `_data/cnn_rotations.json` — the output of `tools/cnn_rotations.py` (rotations on MobileNetV2, Chapter 8).
- `_data/substrate.yml` — formats and schemes under the Table. `_data/families.yml` — Table columns and colours.
- `_data/recipes.yml` — ordered stacks; `match` drives the Finder.
- `_data/labs.yml`, `_data/related.yml` — labs and companion links.
- `_data/ten.yml` — every chapter told to a ten-year-old, with something to try; `sources.md` — generated by `tools/build_sources.py`.
- Generated: `assets/data/techniques.json`, `assets/data/search.json`, `llms.txt`.

## Design system — “Bitplane”

A quiet technical atlas in which everything that measures is quantized:

- **Themes:** eight — sepia (default), light, dark, blueprint (cyanotype with a drafting grid), phosphor (green CRT with scanlines), amber (warm terminal), solder (PCB green with gold pads) and neon (synthwave glow); tokens on `:root[data-theme]`, background effects via `--bgfx`. **Accents:** seven fixed ones, each with a paper-safe and a night-safe value (WCAG ≥ 4.5), plus **Auto** (the default), which takes the theme’s own signature accent (`--theme-acc-d`). **Appearance menu:** opened from an icon-only paint-palette button (never “Aa”, no text label); themes are picked from a grid of miniatures. **Code themes:** eight, selectable from the appearance menu or any code block’s theme menu. **Text:** three sizes, serif or sans prose. All stored in `localStorage['mo-prefs']`. **Sepia warmth:** while Sepia is on, a Night Shift–style slider under the theme row (`assets/js/warmth.js`, shared with every sepia site) shifts the paper, surfaces, ink and rules from near-neutral (Less Warm) through the theme as designed (centre detent) to 3000 K black-body amber (More Warm); accents are untouched and luminance is kept, so contrast holds. Stored in `localStorage['mo-warmth']` and applied before first paint.
- **Type:** Literata (prose), Schibsted Grotesk (headings, UI), Geist Mono (code, labels).
- **Signature pieces:** chapter numbers as 8-bit fields; section numbers with their 8-bit index; a 16-level quantized reading-progress bar; the contents as a register file with a 4-cell meter per chapter, a cell per chapter in the progress word and a two-step **Reset progress**; spec-card ratings as 4-cell meters; algorithm plates with step-through notes; sidenotes in the margin column.
- **Read tracking:** a section counts as read when its end scrolls into view; a chapter is read when all its sections are (or via “Mark chapter as read”). Stored in `localStorage['mo-progress']`; reset from the contents footer or the appearance menu.

## Checks before pushing

```bash
python3 tools/run_snippets.py [0-9]*.md                   # refresh outputs (then re-read the prose)
bundle exec jekyll build --baseurl /model-optimization
node tools/test_labs.js _site/assets/data/techniques.json # must print N/N lab checks passed
```

Open a few pages in all three themes and at phone width (no horizontal page scroll).

## Formulas

- Write maths as `$…$` or `$$…$$`. KaTeX renders it from `assets/vendor/katex`; never load a maths library from a CDN.
- Inside `$…$` in Markdown use `\Vert`, `\vert`, `\lbrace`, `\rbrace`. kramdown eats `\|` and `\{`, and a bare `|` turns the paragraph into a table.
- In algorithm lines, step notes and `_data/techniques.yml` write `a_j`, `W_{ℓ,b}`, `a^α`, `2^(b−1)`. `assets/js/mo-math.js` typesets them. Put identifiers with underscores in `<code>`.
- `node tools/test_math.js _site` checks every formula and runs in CI.

## Figures from papers

- `{% include pfig.html id="quarot" %}` shows a figure from the original paper; data in `_data/paper_figures.yml`, files in `assets/img/papers`.
- Copy a figure only when its source publishes it under a licence that allows it (MIT, Apache-2.0, BSD, CC BY). Append the licence to `assets/img/papers/LICENSES.txt`. Otherwise draw our own diagram and link to the paper.
- Write our own caption that says what to look at, and an `alt` text that carries the same information.
