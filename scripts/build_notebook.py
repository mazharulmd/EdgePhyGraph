"""
Build notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb from notebooks/cells/ on any OS.
Same cell order, ids and metadata as build_notebook.ps1, plus a real syntax check.

    python scripts/build_notebook.py           # write the notebook
    python scripts/build_notebook.py --check   # exit 1 if the notebook is out of date
"""
import argparse
import ast
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELLS = os.path.join(ROOT, "notebooks", "cells")
OUT = os.path.join(ROOT, "notebooks", "EdgePhyGraph_SLM_Colab_L4.ipynb")


def build() -> str:
    cells = []
    for name in sorted(os.listdir(CELLS)):
        base, ext = os.path.splitext(name)
        if ext not in (".md", ".py"):
            continue
        with open(os.path.join(CELLS, name), encoding="utf-8", newline="") as f:
            text = f.read().replace("\r\n", "\n").rstrip("\n")
        cell_id = "cell-" + re.sub(r"[^a-zA-Z0-9_-]", "-", base)
        source = text.splitlines(keepends=True)
        if ext == ".md":
            cells.append({"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": source})
            continue
        ast.parse("\n".join("pass" if ln.startswith(("!", "%")) else ln for ln in text.split("\n")), filename=name)
        cells.append({"cell_type": "code", "execution_count": None, "id": cell_id, "metadata": {},
                      "outputs": [], "source": source})
    nb = {"cells": cells,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
                       "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.10"}},
          "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(nb, ensure_ascii=False, separators=(",", ":"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = build()
    if a.check:
        with open(OUT, encoding="utf-8") as f:
            stale = json.loads(f.read()) != json.loads(text)
        print("notebook is OUT OF DATE" if stale else "notebook matches notebooks/cells/")
        sys.exit(int(stale))
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    print(f"wrote {OUT} ({len(json.loads(text)['cells'])} cells, {len(text) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
