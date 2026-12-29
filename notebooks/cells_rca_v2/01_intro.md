# RCA rerun on benchmark v2 (Colab, L4 GPU)

Repeats the language-model stage of EdgePhyGraph-SLM on the corrected benchmark and answers one question the published run could not: **do the graph tokens help once the detector's findings are already in the prompt as text?**

| | no detector text | detector text |
|---|---|---|
| **no graph tokens** | `text` | `hints` |
| **graph tokens** | `tokens` | `full` (the paper's model) |

Plus `zero_shot` (untrained) and `full_shuffled` (the trained `full` model, shown the graph tokens of another window). Three dataset seeds, Qwen2.5-7B, 15 jobs. The comparisons and what will be concluded from them were fixed beforehand in `experiments/rca_v2/PLAN.md`.

**How to run**
1. Runtime → Change runtime type → **L4 GPU**.
2. Run the cells from top to bottom. The smoke test (cell 3) prints a time forecast for the whole queue on your GPU.
3. If Colab disconnects, run the cells again. With Google Drive switched on in cell 1, finished jobs are kept and skipped.
4. The last cell downloads `rca_v2_results_7B.zip`. It contains every generated report, so all scores can be recomputed without a GPU.
