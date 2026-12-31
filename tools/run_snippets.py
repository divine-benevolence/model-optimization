#!/usr/bin/env python3
"""Run the Python code blocks in chapters and keep their printed output honest.

A ```python block that is immediately followed by a ```text block is executed
(each block in a fresh interpreter, 120 s limit) and the text block is replaced
by what the code actually printed.  Blocks whose first line is `# no-run` are
skipped (they need a GPU, a model download or a vendor toolkit).

    python3 tools/run_snippets.py 07_llm_weight_only.md        # fill outputs
    python3 tools/run_snippets.py --check [0-9]*.md            # fail if stale
"""
import os
import re
import subprocess
import sys
import tempfile

BLOCK = re.compile(r"```python\n((?:(?!```).)*?)```\n\n```text\n((?:(?!```).)*?)```", re.S)


def run(code: str) -> str:
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "snippet.py")
        with open(path, "w") as f:
            f.write(code)
        env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        p = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, text=True, timeout=120, env=env)
        if p.returncode != 0:
            raise RuntimeError(p.stderr[-2000:])
        return p.stdout


def main(argv):
    check = "--check" in argv
    files = [a for a in argv if not a.startswith("--")]
    stale = failed = 0
    for fn in files:
        src = open(fn).read()
        n = 0

        def sub(m):
            nonlocal n, stale, failed
            code, old = m.group(1), m.group(2)
            if code.lstrip().startswith("# no-run"):
                return m.group(0)
            n += 1
            try:
                out = run(code)
            except Exception as e:  # report and keep going
                print(f"{fn}: block {n} FAILED\n{e}", file=sys.stderr)
                failed += 1
                return m.group(0)
            if out != old:
                stale += 1
                if check:
                    print(f"{fn}: block {n} output differs", file=sys.stderr)
            return f"```python\n{code}```\n\n```text\n{out}```"

        new = BLOCK.sub(sub, src)
        if not check and new != src:
            open(fn, "w").write(new)
        print(f"{fn}: {n} block(s) run")
    if failed:
        sys.exit(2)
    if check and stale:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
