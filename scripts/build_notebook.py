"""
Build the Colab notebooks from their cell files on any OS:
    notebooks/cells/         -> notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb
    notebooks/cells_rca_v2/  -> notebooks/RCA_Rerun_v2_Colab_L4.ipynb
Same cell order, ids and metadata as build_notebook.ps1, plus a real syntax check.

    python scripts/build_notebook.py           # write the notebooks
    python scripts/build_notebook.py --check   # exit 1 if a notebook is out of date
"""
import argparse
import ast
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOKS = {"cells": "EdgePhyGraph_SLM_Colab_L4.ipynb", "cells_rca_v2": "RCA_Rerun_v2_Colab_L4.ipynb"}


def build(cells_dir: str) -> str:
    cells = []
    for name in sorted(os.listdir(cells_dir)):
        base, ext = os.path.splitext(name)
        if ext not in (".md", ".py"):
            continue
        with open(os.path.join(cells_dir, name), encoding="utf-8", newline="") as f:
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
    stale = False
    for cells, name in NOTEBOOKS.items():
        text, out = build(os.path.join(ROOT, "notebooks", cells)), os.path.join(ROOT, "notebooks", name)
        if a.check:
            old = None
            if os.path.exists(out):
                with open(out, encoding="utf-8") as f:
                    old = json.loads(f.read())
            differs = old != json.loads(text)
            stale |= differs
            print(f"{name} is OUT OF DATE" if differs else f"{name} matches notebooks/{cells}/")
        else:
            with open(out, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            print(f"wrote {out} ({len(json.loads(text)['cells'])} cells, {len(text) / 1024:.1f} KB)")
    sys.exit(int(stale))


if __name__ == "__main__":
    main()
