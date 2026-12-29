# IEEE Internet of Things Journal (IEEE IoT-J) — Submission Checklist & Portal Guide

This checklist covers every field and step required to submit **`EdgePhyGraph-SLM`** to the ***IEEE Internet of Things Journal*** via the IEEE Author Portal (ScholarOne).

---

## 1. Pre-Upload 30-Second Edits in Overleaf

1. Upload **`paper/EdgePhyGraph_SLM_Overleaf.zip`** to Overleaf (`New Project -> Upload Project`).
2. Set **Menu -> Compiler** to **`pdfLaTeX`** and **TeX Live** to **2024 or newer**.
3. Open **`main.tex`** lines **31–38** and replace ONLY the 5 author metadata placeholders:
   - Author names and IEEE membership grades (`Student Member, IEEE` / `Member, IEEE` / `Senior Member, IEEE`)
   - Corresponding author name
   - `[Department]`, `[University]`, `[City, Country]`, `[author@university.edu]`, `[0000-0000-0000-0000]`
   - Running header surname (`Author` on line 38 -> your first author's surname)
   - Delete `\newcommand{\tbd}[1]{...}` on line 19 once all 5 author placeholders are filled.
   - *(Optional)* Uncomment `\section*{Acknowledgment}` if supported by a grant. Leave `\begin{IEEEbiographynophoto}` commented for initial submission (they do not fit within the 8-page limit without further cuts).
4. Recompile and verify:
   - **0 LaTeX/BibTeX errors** and **0 `[?]` / `??`** unresolved citations or cross-references
   - **Total page count <= 8 pages** (currently 8 pages with pdfLaTeX / TeX Live 2023, with little free space on page 8; complimentary limit is 8 pages on Traditional/Subscription track)
   - Tables I–VIII and Figs. 1–3 sit cleanly with no margin overflow
5. Download the Overleaf-compiled **`main.pdf`** — upload **that** PDF to IEEE Author Portal (`paper/EdgePhyGraph_SLM_Paper.pdf` is a local pdfLaTeX build that still has the author placeholders).
6. Fill the same author details at the bottom of **`paper/cover_letter.tex`** (lines 33–35), compile or copy its text into the Cover Letter field.

---

## 2. IEEE Author Portal Copy-Paste Metadata

- **Journal:** *IEEE Internet of Things Journal*
- **Manuscript Type:** `Regular Paper`
- **Area / Track:** `IoT Security and Edge Intelligence`
- **Review Model:** `Single-Blind` (keep author names visible on the manuscript)
- **Publication Model:** `Traditional (Subscription)` — **\$0 APC** for <= 8 pages (mandatory overlength fee applies from page 9)
- **Title:**
  > EdgePhyGraph-SLM: Physics-Grounded Multi-Modal Graph-Language Alignment for Stealthy FDIA Detection and Root-Cause Analysis in Smart Grid IIoT
- **Abstract (247 words — within IEEE IoT-J's 150–250 word single-paragraph limit, 0 citations):**
  > Smart-grid Industrial Internet of Things (IIoT) deployments connect Phasor Measurement Units (PMUs) and substation gateways over wide-area networks. Stealthy False Data Injection Attacks (FDIAs) satisfy the AC power-flow equations and evade residual-based Bad Data Detectors (BDD), and most deep detectors raise alarms without a diagnosis. We present EdgePhyGraph-SLM, a dual-timescale graph-language framework for FDIA detection, localization, and Root-Cause Analysis (RCA). A Python testbed couples AC power flow with C37.118-style gateway traffic on IEEE 39-bus and 118-bus grids. A Physics-Weighted Heterogeneous Spatio-Temporal Graph Neural Network (PH-STGNN) fuses physical telemetry with eight traffic features through admittance-biased attention. A projector passes the top-K bus embeddings, together with the detector output as text, to a 4-bit Qwen2.5 model that writes the RCA report. When training and test attacks share their targets, PH-STGNN reaches 99.08% (98.55%) detection F1 and 94.76% (94.78%) localization F1 on the 39-bus (118-bus) grid in about 7 ms per window on an NVIDIA L4 GPU. Our audit shows this setting is too easy: a nearest-neighbor lookup reaches 97.61% detection F1 on the 39-bus grid, and packet padding partly reveals the label. On a corrected benchmark with random targets per episode, a smaller PH-STGNN reaches 92.7% (78.2%) detection F1 and 75.0% (58.5%) localization F1. There, adding graph tokens to the detector text raises RCA report accuracy by 2.2 points (95% CI 0.7–3.6) for known targets, but a fixed template filled by the detector is 4.9 points more accurate than the language model. We release code, audit, and corrected benchmark.
- **Keywords (Alphabetical — IEEE IoT-J Style):**
  `Edge intelligence`, `false data injection attack (FDIA)`, `heterogeneous graph neural network`, `Industrial Internet of Things (IIoT)`, `root-cause analysis (RCA)`, `small language model (SLM)`, `smart grid security`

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
- [ ] All co-authors have read and approved the corrected version, including Section VI-E (validity audit)
- [x] RCA stage rerun on benchmark v2 (`experiments/rca_v2/summary_7B.md`)
- [ ] All co-authors accept the main negative result: a fixed template is more accurate than the language model
- [ ] IEEE generative-AI disclosure policy reviewed and answered truthfully on the submission form and in the Acknowledgment (AI assistance was used for manuscript text, code, and audit scripts)
- [ ] Manuscript PDF checked visually page-by-page after Overleaf `pdfLaTeX` compile
- [ ] Cover letter attached / pasted
- [ ] Executed Colab `.ipynb` archived safely in Google Drive for potential Round-1 reviewer questions
