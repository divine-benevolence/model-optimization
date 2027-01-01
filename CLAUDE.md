# CLAUDE.md: Model Optimization, the field atlas

Instructions for any assistant (or person) editing this repository. PROMPT.md is the authoring spec: accuracy rules, the
chapter skeleton and every HTML component.

## Standing rules from the owner

1. **The last page is always the references page.** `sources.md` stays the final entry of `_config.yml` → `navigation`. It
   is generated from the `## References` table of every chapter, `_data/paper_figures.yml` and `tools/sources_extra.yml`:
   add the source there, run `python3 tools/build_sources.py`, and commit both together.
2. **The appearance selector is a paint-palette icon, icon only.** Never a label, never "Aa".
3. **Be creative and visual.** Every chapter has at least one live lab, "Check Yourself", a summary for a ten-year-old with
   something to try (`_data/ten.yml`, printed by `_includes/ten.html`), and its sources.
4. **Nothing appears out of nowhere.** The Big Picture comes first; new terms go into `glossary.md`.
5. **Numbers are honest.** Computed by a block that ran, or cited with a date. A lab that simplifies says so.
6. **Plain words** in everything new. No hype, no emoji.

## Build and check

```bash
bundle exec jekyll build --baseurl /model-optimization          # LC_ALL=C.UTF-8
node tools/test_labs.js _site/assets/data/techniques.json       # labs, atlas, finder, Big Picture against the chapters
node tools/test_math.js _site                                   # every formula renders
python3 tools/build_sources.py --check                          # sources.md matches the References tables
python3 tools/check_site.py _site /model-optimization           # the rules above, and every internal link
python3 tools/run_snippets.py --check [0-9]*.md                 # code blocks print what the chapters say
```

## Layout

- `_data/techniques.yml`: the 120 techniques of the Table, the Finder and the Datatype Map. `_data/bigpic.yml` with
  `assets/js/mo-bigpic.js` and `mo-scrolly.js`: the 25 scenes of the Big Picture.
- `_data/labs.yml` lists every lab. `assets/js/mo-labs.js` has the first eleven and the helpers, `mo-labs2.js` the others:
  a pure function in `Q`, tested by `tools/test_labs.js`, and a renderer `lab(name, …)`. The page loads `mo-labs2.js` first.
- `warmth.js` (the sepia slider) is shared byte for byte with the other guides.

## Footer bar and search tags

- `assets/js/footbar.js` adds Star, Bookmark, Share, Cite and the visitor count after the feedback link. The file is the same
  in every guide: change it everywhere at once.
- `_includes/seo.html` writes the canonical address, preview card and citation tags. The preview picture is
  `assets/social.png` (1200 × 630, a screenshot of the home page): retake it after a redesign.

## Step-by-step walkthroughs

- `<details class="walk" id="walk-ID" data-walk="PACK/ID"><summary>Title</summary></details>` on one line, with a blank line on both sides. It is always
  closed at first. Opened, it lists every step with its formula and variables, then runs the same steps on real tensors: each formula is
  drawn with the tensors in the places of their names, and large tensors as a stack of channels.
- `assets/js/walk.js` is the engine and explains the format at the top; `assets/css/walk.css` its look. Packs here: `walk-calib.js`, `walk-kd.js`, `walk-llmq.js`, `walk-net.js`, `walk-prune.js`, `walk-ptq.js`, `walk-qat.js`.
  Engine, style, packs and `tools/test_walks.js` are the same files in every guide: change them everywhere at once.
- `node tools/test_walks.js` runs every walkthrough with every setting. Numbers are computed in the page, never typed.

## Languages

- The chapters are written in English only. `assets/js/i18n.js` shows them in Chinese, block by block, from the generated dictionaries in
  `i18n/zh/`. It is the same file in every guide: change it everywhere at once. Never edit a dictionary by hand.
- After an edit the changed paragraph shows in English until the dictionaries are made again. How:
  `scripts/guides-i18n/README.md` in `divine-benevolence.github.io`.
- `translate="no"` on an element keeps it, and all inside it, in English.
