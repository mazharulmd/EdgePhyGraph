# IEEE Internet of Things Journal (IEEE IoT-J) — Submission Checklist & Portal Guide

This checklist covers every field and step required to submit **`EdgePhyGraph`** to the ***IEEE Internet of Things Journal*** via the IEEE Author Portal (ScholarOne).

---

## 1. Pre-Upload 30-Second Edits in Overleaf

1. Upload **`paper/EdgePhyGraph_SLM_Overleaf.zip`** to Overleaf (`New Project -> Upload Project`).
2. Set **Menu -> Compiler** to **`pdfLaTeX`** and **TeX Live** to **2024 or newer**.
3. Open **`main.tex`** lines **28–36** and replace ONLY the 5 author metadata placeholders:
   - Author names and IEEE membership grades (`Student Member, IEEE` / `Member, IEEE` / `Senior Member, IEEE`)
   - Corresponding author name
   - `[Department]`, `[University]`, `[City, Country]`, `[author@university.edu]`, `[0000-0000-0000-0000]`
   - Running header surname (`Author` in `\markboth` -> your first author's surname)
   - Delete `\newcommand{\tbd}[1]{...}` on line 18 once all 5 author placeholders are filled.
   - Edit `\section*{Acknowledgment}` so that the AI disclosure matches what was really done (see Section 4), and add funding if there is any. Leave `\begin{IEEEbiographynophoto}` commented for initial submission (they do not fit within the 8-page limit without further cuts).
4. Recompile and verify:
   - **0 LaTeX/BibTeX errors** and **0 `[?]` / `??`** unresolved citations or cross-references
   - **Total page count <= 8 pages** (currently 8 pages with pdfLaTeX / TeX Live 2023; complimentary limit is 8 pages on Traditional/Subscription track)
   - Tables I–VIII and Figs. 1–2 sit cleanly with no margin overflow
5. Download the Overleaf-compiled **`main.pdf`** — upload **that** PDF to IEEE Author Portal (`paper/EdgePhyGraph_SLM_Paper.pdf` is a local pdfLaTeX build that still has the author placeholders).
6. Fill the same author details at the bottom of **`paper/cover_letter.tex`** (lines 38–40), compile or copy its text into the Cover Letter field.

---

## 2. IEEE Author Portal Copy-Paste Metadata

- **Journal:** *IEEE Internet of Things Journal*
- **Manuscript Type:** `Regular Paper`
- **Area / Track:** `IoT Security and Edge Intelligence`
- **Review Model:** `Single-Blind` (keep author names visible on the manuscript)
- **Publication Model:** `Traditional (Subscription)` — **\$0 APC** for <= 8 pages (mandatory overlength fee applies from page 9)
- **Title:**
  > EdgePhyGraph: Locating Stealthy AC False Data Injection in Smart-Grid IIoT by Inverting the Attack Manifold
- **Abstract (242 words — within IEEE IoT-J's 150–250 word single-paragraph limit, 0 citations):**
  > Substation gateways and phasor measurement units make the smart grid an Industrial Internet of Things (IIoT) system, and an attacker on these links can forge telemetry that satisfies the AC power-flow equations. Such false data injection attacks (FDIAs) pass residual tests. Learned detectors classify them, although their form is known: a state bias mapped through the power-flow equations. We present EdgePhyGraph, a detector that inverts this map. A graph network forecasts the injections without an attack, their uncertainty, and a sparse prior. A differentiable layer solves for the state bias on the current AC Jacobian and returns alarm, location, and correction. We show that no snapshot test can beat its false-alarm rate on such attacks, and we bound any detector by how well the injections can be predicted. On our earlier benchmark, a nearest-neighbor lookup reaches 97.6% detection F1. We release a corrected one, where it reaches 45.9%. Over five dataset seeds, EdgePhyGraph localizes known targets on the 39-bus grid as well as the best of ten baselines. It improves localization F1 by 2.3 points for unseen targets and by 9.0 points on the 118-bus grid. With one gateway silent, it keeps 72.1% on 39 buses, and a tuned graph network 66.4%. The least visible of 100 random attacks of 25% size is still caught in 90.0% of cases on 39 buses, but only in 0.8% on 118 buses. A fixed template writes more accurate incident reports than a 7B language model.
- **Keywords (Alphabetical — IEEE IoT-J Style):**
  `AC state estimation`, `attack localization`, `cyber-physical security`, `false data injection attack (FDIA)`, `graph neural network`, `Industrial Internet of Things (IIoT)`, `physics-informed learning`, `smart grid`

---

## 3. Verified Suggested Reviewers (5 Active Authors in IEEE IoT-J / IEEE TSG)

*All names, affiliations, and institutional emails below were verified directly from their published IEEE Xplore papers cited in Section II. Verify you have no conflict of interest before listing.*

| # | Name | Affiliation | Email | Expertise Match |
| :-: | --- | --- | --- | --- |
| 1 | **Wei Xia** | Univ. of Electronic Science and Technology of China (UESTC), Chengdu, China | `wx@uestc.edu.cn` | GCAT & Hodge-GNN locational FDIA detection (IEEE IoT-J 2024, TSG 2024) |
| 2 | **Alfan Presekal** | Delft University of Technology (TU Delft), Delft, The Netherlands | `A.Presekal@tudelft.nl` | Cyber-physical power grid co-simulation & GNN attack graphs (IEEE TSG 2023) |
| 3 | **Alexandru Stefanov** | Delft University of Technology (TU Delft), Delft, The Netherlands | `A.I.Stefanov@tudelft.nl` | Cyber-resilient power grids, OT/SCADA security & CPS testbeds (IEEE TSG 2023) |
| 4 | **Omar Abdul Wahab** | Polytechnique Montreal, Montreal, QC, Canada | `omar.abdul-wahab@polymtl.ca` | Edge-gateway IoT IDS + LLM semantic intrusion reasoning (IEEE IoT-J 2026) |
| 5 | **Saeid Jamshidi** | Polytechnique Montreal, Montreal, QC, Canada | `jamshidi.saeid@polymtl.ca` | Real-time IoT intrusion reasoning with ML IDS and LLMs (IEEE IoT-J 2026) |

---

## 4. Final Compliance Pre-Flight

- [ ] All co-authors have registered **ORCID iDs** and linked them in IEEE Author Portal
- [ ] Plagiarism / similarity check run (e.g., iThenticate/Turnitin; target < 15% overall, < 2% single source)
- [ ] All co-authors have read and approved the rewritten paper: new title, new main contribution (attack-manifold inversion), results on benchmark v2, audit of v1 in Section V-B
- [x] RCA stage rerun on benchmark v2 (`experiments/rca_v2/summary_7B.md`)
- [ ] All co-authors accept the negative results: a fixed template is more accurate than the language model, and holding the last clean reading corrects telemetry better than the inversion
- [ ] Search in IEEE Xplore and Scopus for "state bias", "Jacobian" and "recovery" with FDIA done by a co-author (only Consensus, Crossref and arXiv were searched)
- [ ] The sentence in the cover letter about prior publication, other venues and co-author approval is true
- [ ] **AI disclosure in the Acknowledgment is correct and complete.** IEEE requires that AI-generated text, figures, images and code are disclosed there, with the name of the system, the sections, and the level of use. The draft names Claude Code for the text of all sections, code, figures, tables, the inversion layer and the proofs. Add any other AI system that was used, including for the first version of the repository, and correct what does not match
- [ ] Every author has read the full text and can explain and defend the method, the proofs of Propositions 1 and 2, and the code. The last sentence of the Acknowledgment says that the authors are responsible for all content
- [ ] Manuscript PDF checked visually page-by-page after Overleaf `pdfLaTeX` compile
- [ ] Cover letter attached / pasted
- [ ] Executed Colab `.ipynb` archived safely in Google Drive for potential Round-1 reviewer questions
