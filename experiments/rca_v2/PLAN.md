# Plan of the RCA rerun on benchmark v2

Written and committed before any of these models was trained. Changes after the first full job must be added at the end with a date and a reason.

## Question

Does the graph-language bridge of EdgePhyGraph-SLM improve root-cause reports beyond what the detector's findings, written as text, already provide?

The published run cannot answer this. Its text-only baseline lacked both the graph tokens and the detector's text, its reference reports largely repeated training reports, and its language model was trained on windows on which the detector had itself been trained.

## Design

| Condition | Graph tokens | Detector text (alarm, suspect buses, top-K) | Trained |
|---|---|---|---|
| `zero_shot` | no | no | no |
| `text` | no | no | yes |
| `hints` | no | yes | yes |
| `tokens` | yes | no | yes |
| `full` | yes | yes | yes |
| `full_shuffled` | from another window | yes | the `full` model |

- **Baselines:** `zero_shot` and `text` are the paper's zero-shot and text-only baselines and see raw telemetry only. `hints` is new.
- **Same for all:** base model (Qwen2.5-7B-Instruct, pinned revision), prompt apart from the marked parts, training windows and their order, 2 epochs, all hyperparameters (those of the published run), greedy decoding. Token conditions also train the SwiGLU projector after 15 epochs of InfoNCE alignment, as in the paper.
- **Data:** IEEE 39-bus, dataset seeds 42, 43 and 44. The detectors are the stored PH-STGNN models of `experiments/v2/` with their recorded thresholds, not retrained.
- **Training:** 660 windows per seed from 330 new episodes that the detector never saw. On its own training windows the detector is nearly perfect, which would teach the language model to trust it too much.
- **Evaluation:** one randomly chosen window per episode, 110 `test` and 110 `zeroday` episodes per seed. Attack episodes contribute a window under attack. `zeroday` attacks hit buses that no training attack targeted.
- **Differences from the published settings:** the generation limit is 288 tokens instead of 180, because v2 reports are longer, and reference reports list the complete cut-set instead of its first eight buses.

## Outcome

Primary metric `accuracy`: the mean of the statements a report makes, each scored in [0, 1].

- Attack windows: alarm raised, attack type, target buses (F1), cut-set buses (F1), gateways (F1). A missed attack scores 0 on all.
- Benign windows: normal operation reported, correct event type, no isolation ordered. A false alarm scores 0 on all.
- Text that reports neither an attack nor normal operation scores 0.

Secondary, reported without tests: every single statement, the bias signs, the paper's PCS and EG-HR, and the strict PCS. PCS is not primary because it accepts reports that name the wrong attack.

## Comparisons

Paired by episode, difference in `accuracy` on `test`, pooled over the three seeds (330 episodes). Two-sided sign-flip test with 100,000 draws, 95% bootstrap interval, Holm correction over these six:

1. `full - hints`: do graph tokens add anything once the detector's text is there? **This is the main question.**
2. `full - text`: the contrast closest to the published one
3. `tokens - text`: do graph tokens help on their own?
4. `full - full_shuffled`: does the trained model use the content of the tokens?
5. `full - template`: is the language model better than the detector plus a fixed template and logistic regressions?
6. `full - nearest_report`: is it better than copying the report of the most similar training window?

The same six on `zeroday` are secondary, with their own Holm correction.

**Resolution.** If the per-episode difference has a standard deviation of 25 points, 330 episodes detect a true difference of about 5 points with 80% power at the strictest Holm step (normal approximation). Smaller effects may stay undetected.

## What will be concluded

| Result for `full - hints` | Statement in the paper |
|---|---|
| Holm p < 0.05, positive, same sign in all three seeds | Graph tokens improve the reports by the measured amount |
| Holm p < 0.05, positive, but not in every seed | An improvement on average that is not stable across training runs |
| Holm p >= 0.05 | No improvement shown; the interval is reported as the range that remains possible |
| Holm p < 0.05, negative | Graph tokens make the reports worse |

If `full - template` is not positive with Holm p < 0.05, the paper will say that the language model was not shown to be more accurate than a template. All conditions and controls are reported whatever they show.

## Limits

- Three training runs per condition. The test treats episodes as the random unit, so the per-seed differences are the only view of training variance.
- One grid, one base model, simulated data. The Qwen2.5-3B run is optional and descriptive.
- The telemetry text lists only the eight most extreme bus readings, as in the published prompt. `text` measures that prompt, not what a language model could do with all readings.
- `template` uses the same training windows and frozen embeddings, but its regressions were chosen by us and only once. It is a reference point, not a tuned competitor. It was inspected before this plan was written and scores 73% on `test`; the language-model conditions had not been run.
