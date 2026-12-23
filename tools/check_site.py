#!/usr/bin/env python3
"""Rules of the guide, checked in the sources and in the built site.

    python3 tools/check_site.py                            # the sources
    python3 tools/check_site.py _site /model-optimization  # ... and every link of the built site

Sources: "Sources & Further Reading" is the last page of the navigation; the appearance button is the paint palette
alone; every chapter has a lab, Key Takeaways, Check Yourself, References and an entry in _data/ten.yml; every lab is
in _data/labs.yml with its chapter; no inline styles. Site: the JSON parses, the child summary is on every chapter,
every internal link leads somewhere.
"""
import glob, html.parser, json, os, re, sys, urllib.parse

import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FENCE = re.compile(r"^(```|~~~).*?^\1", re.S | re.M)


def read(rel):
    return open(os.path.join(ROOT, rel), encoding="utf-8").read()


def lint():
    errors = []
    nav = [i for i in yaml.safe_load(read("_config.yml"))["navigation"] if i["url"]]
    if nav[-1]["url"] != "/sources":
        errors.append(f"_config.yml: /sources must be the last page of the navigation (last is {nav[-1]['url']})")
    m = re.search(r'<button[^>]*id="prefsOpen"[^>]*>(.*?)</button>', read("_layouts/default.html"), re.S)
    if not m or 'class="palette-ic"' not in m[1] or re.sub(r"<[^>]+>", "", m[1]).strip():
        errors.append("_layouts/default.html: #prefsOpen must hold only the palette-ic icon")
    ten, labs = yaml.safe_load(read("_data/ten.yml")), yaml.safe_load(read("_data/labs.yml"))
    code = read("assets/js/mo-labs.js") + read("assets/js/mo-labs2.js")
    for lab in labs:
        if f'data-lab="{lab["name"]}"' not in read(lab["ch"] + ".md"):
            errors.append(f"_data/labs.yml: {lab['name']} is not in {lab['ch']}.md")
        if not re.search(rf"LABS\.{lab['name']} =|lab\('{lab['name']}'", code):
            errors.append(f"_data/labs.yml: {lab['name']} has no renderer")
    names = {lab["name"] for lab in labs}
    for path in sorted(glob.glob(os.path.join(ROOT, "*.md"))):
        name = os.path.basename(path); src = open(path, encoding="utf-8").read(); body = FENCE.sub("", src)
        if name in ("CLAUDE.md", "PROMPT.md"):
            continue
        for m in re.finditer(r'\sstyle\s*=\s*"', body):
            errors.append(f"{name}: inline style near {body[max(0, m.start() - 40):m.start() + 30]!r}")
        if re.match(r"\d\d_", name):
            for h in ("## Key Takeaways", "## Check Yourself", "## References"):
                if "\n" + h not in body:
                    errors.append(f"{name}: no {h}")
            used = set(re.findall(r'data-lab="(\w+)"', body))
            if not used:
                errors.append(f"{name}: no lab")
            errors += [f"{name}: lab {x} is not in _data/labs.yml" for x in used - names]
            e = ten.get(name[:-3])
            if not e or not e.get("a") or not e.get("t"):
                errors.append(f"_data/ten.yml: no summary for {name[:-3]}")
    return errors


class Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []
    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if v and ((k == "href" and tag in ("a", "link")) or (k == "src" and tag in ("script", "img", "source", "track", "video"))
                      or (k == "poster" and tag == "video")):
                self.links.append(v)


def check_site(site, base):
    errors = []
    for rel in ("assets/data/techniques.json", "assets/data/search.json"):
        try:
            json.load(open(os.path.join(site, rel), encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{rel}: invalid JSON ({e})")
    pages = sorted(glob.glob(os.path.join(site, "**", "*.html"), recursive=True))
    for page in pages:
        text = open(page, encoding="utf-8").read(); p = Links(); p.feed(text)
        if re.match(r"(\d\d_|big_picture)", os.path.basename(page)) and 'class="ten"' not in text:
            errors.append(f"{os.path.relpath(page, site)}: no summary for a ten-year-old")
        for href in p.links:
            u = urllib.parse.urlparse(href)
            if u.scheme or u.netloc or href.startswith(("#", "mailto:", "javascript:", "data:")):
                continue
            path = urllib.parse.unquote(u.path)
            if path.startswith(base + "/") or path == base:
                target = os.path.join(site, path[len(base):].lstrip("/"))
            elif path.startswith("/"):
                errors.append(f"{os.path.relpath(page, site)}: link outside the base url: {href}"); continue
            else:
                target = os.path.normpath(os.path.join(os.path.dirname(page), path))
            if path.endswith("/") or os.path.isdir(target):
                target = os.path.join(target, "index.html")
            if not (os.path.exists(target) or os.path.exists(target + ".html")):
                errors.append(f"{os.path.relpath(page, site)}: broken link {href}")
    return errors, len(pages)


def main(argv):
    errors = lint(); msg = "sources lint clean"
    if argv:
        site_errors, n = check_site(argv[0], argv[1].rstrip("/") if len(argv) > 1 else "")
        errors += site_errors; msg += f"; {n} built pages, links and JSON checked"
    for e in errors:
        print("ERROR", e)
    print(msg if not errors else f"{len(errors)} problem(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
