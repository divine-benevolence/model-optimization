#!/usr/bin/env python3
"""Write sources.md, the last page of the site, from the References table of every chapter, the figures shown from
papers (_data/paper_figures.yml) and tools/sources_extra.yml. Each source appears once, with the chapters that use it.

    python3 tools/build_sources.py           # rewrite sources.md
    python3 tools/build_sources.py --check   # exit 1 if sources.md is out of date
"""
import pathlib, re, sys, yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
KINDS = [('papers', 'Papers', 'Research papers and technical reports, by year.'),
         ('code', 'Code and models', 'Repositories and model pages.'),
         ('docs', 'Documentation, standards and vendor material', 'What the makers of the hardware and the tools write themselves. Their figures about themselves are claims.'),
         ('other', 'Articles, courses and other pages', '')]
PAPER = ('arxiv.org', 'neurips.cc', 'openreview', 'aclanthology', 'mlr.press', 'doi.org', 'thecvf', 'ieeexplore', 'dl.acm', 'jmlr', 'usenix', 'biorxiv', 'nature.com', 'springer', 'semanticscholar', 'papers.nips')
CODE = ('github.com', 'huggingface.co')
DOCS = ('docs.', 'nvidia.com', 'opencompute', 'intel.com', 'qualcomm', 'apple.com', 'amd.com', 'arm.com', 'pytorch.org', 'onnxruntime', 'openvino', 'google.dev', 'tensorflow.org', 'xilinx', 'cerebras', 'groq', 'documentation', 'ultralytics', 'nvidia.github.io', 'quic.github.io', 'apple.github.io', 'sony.github.io')


def rows(path):
    m = re.search(r'^## References\n(.*?)(?=^\*\*Next|^\[←|\Z)', path.read_text(encoding='utf-8'), re.S | re.M)
    for line in (m.group(1).splitlines() if m else []):
        if line.startswith('|') and not re.match(r'\|\s*(Source|-)', line):
            c = [x.strip() for x in line.strip().strip('|').split(' | ')]
            if len(c) >= 4:
                yield c[0], c[1], c[2], ' | '.join(c[3:])


def kind(link):
    u = (re.search(r'\]\((https?://[^)]+)\)', link) or [None, ''])[1].lower()
    host = re.sub(r'^https?://(www\.)?', '', u)
    for name, keys in (('papers', PAPER), ('code', CODE), ('docs', DOCS)):
        if any(k in host for k in keys):
            return name
    return 'papers' if u.endswith('.pdf') and 'nvidia' not in host else 'other'


def key(name, link):
    ax = re.search(r'arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})', link)
    if ax:
        return 'arxiv ' + ax[1]
    u = re.search(r'\]\((https?://[^)#]+)', link)
    return u[1].rstrip('/').lower() if u else re.sub(r'\W+', ' ', name.lower())


def build():
    seen = {}

    def add(name, by, link, page, lab):
        e = seen.setdefault(key(name, link), dict(name=name, by=by, link=link, at=[]))
        if (lab, page) not in e['at']:
            e['at'].append((lab, page))
    for ch in sorted(ROOT.glob('[0-9][0-9]_*.md')):
        for name, by, link, _ in rows(ch):
            add(name, by, link, ch.name, str(int(ch.name[:2])))
    figs = yaml.safe_load((ROOT / '_data/paper_figures.yml').read_text(encoding='utf-8'))
    extra = yaml.safe_load((ROOT / 'tools/sources_extra.yml').read_text(encoding='utf-8'))
    out = ['---', 'title: "Sources & Further Reading"', 'description: "Every paper, repository, standard, vendor document and tool used to write this guide, with the chapters that use it."', 'wide: true', '---', '',
           '[← Back to Contents](./README.md)', '', '# Sources & Further Reading', '',
           f'<p class="hh-dek">Everything this guide stands on: {len(seen)} sources from the reference tables of the chapters, the figures reproduced from papers, and the software that made the site. The numbers at the end of a line are the chapters that use the source; their tables say what for.</p>', '',
           '<!-- Written by tools/build_sources.py. Do not edit: change the References table of a chapter or tools/sources_extra.yml. -->', '']
    groups = {k: [] for k, _, _ in KINDS}
    for e in seen.values():
        groups[kind(e['link'])].append(e)

    def year(e):
        y = re.findall(r'\b(19\d\d|20\d\d)\b', e['by'])
        return (int(y[-1]) if y else 9999, e['name'].lower())
    for k, title, note in KINDS:
        if not groups[k]:
            continue
        out += [f'## {title}', '', f'{len(groups[k])} entries. {note}'.strip(), '']
        for e in sorted(groups[k], key=year):
            at = ', '.join(f'[{l}]({p})' for l, p in e['at'])
            out.append(f"- **{e['name'].replace('**', '')}**, {e['by']}. {e['link']} · chapter{'s' if len(e['at']) > 1 else ''} {at}")
        out.append('')
    out += ['## Figures reproduced from papers', '', 'Shown with credit under the licence of the repository they come from; the texts are in [LICENSES.txt](assets/img/papers/LICENSES.txt).', '']
    for f in figs.values():
        out.append(f"- {f['by']}, [arXiv:{f['paper']}](https://arxiv.org/abs/{f['paper']}), from [{f['repo']}](https://github.com/{f['repo']}), {f['lic']}")
    out.append('')
    for g in extra:
        out += [f"## {g['title']}", ''] + ([g['note'], ''] if g.get('note') else []) + [f"- **{i['n']}**, {i['by']}. [{re.sub('^https?://', '', i['u']).rstrip('/')}]({i['u']}) · {i['w']}" for i in g['items']] + ['']
    out += ['[← Back to Contents](./README.md)', '']
    return '\n'.join(out), len(seen)


if __name__ == '__main__':
    text, n = build(); p = ROOT / 'sources.md'
    if '--check' in sys.argv:
        ok = p.exists() and p.read_text(encoding='utf-8') == text
        print(f'sources.md: {n} sources, ' + ('up to date' if ok else 'STALE, run tools/build_sources.py')); sys.exit(0 if ok else 1)
    p.write_text(text, encoding='utf-8'); print(f'sources.md: {n} sources written')
