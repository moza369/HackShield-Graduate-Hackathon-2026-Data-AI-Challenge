# VeriClaim — MIATECH submission

A fully local pipeline that turns an automobile claim file into a traceable
decision proposal for a claims handler. Extraction, consistency checks, fraud
scoring and the decision are **deterministic**; every conclusion cites evidence
that a validator checks for **existence** and for **support**; the arbiter decides
from the EvidenceStore alone, with no access to the raw pieces.

Two **optional, local** AI aids, both **off by default**, can propose extra
evidence: a local language model (qwen3.5:4b through Ollama) for repair estimates
the rules cannot fully read, and Tesseract OCR for scanned PDFs. They never decide:
their values are marked by origin, kept below every decision threshold, and send
the claim to a handler (see [AI and OCR](#ai-and-ocr-optional-local-off-by-default)).

> Status: pipeline, CLI, results, evaluation, demo interface, optional LLM and OCR
> aids, and an independent AI evaluation are complete. Photos are validated
> (format, size, quality) but their content is **not** analysed; no damage-detection
> model is included (see [Limitations](#limitations)).

## Quick start (clean checkout)

Requires Python 3.10+. No API key and no network at run time. The default
pipeline needs no model; the optional AI aids need a local Ollama with
`qwen3.5:4b` and/or the `tesseract` and `pdftoppm` programs (see below).

```bash
git clone <repo> && cd <repo>
git checkout BRANCH_MIATECH
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest                                        # full test suite
python -m vericlaim process data/synthetic-dataset --claim-id CLM-SYN-001
python -m vericlaim results                             # regenerate results/ (deterministic)
python -m vericlaim evaluate                            # regenerate metrics.json + runtime-report.json
```

## CLI

```text
python -m vericlaim process <claim.json | kit directory> [--claim-id ID] [--out DIR] [--json] [--explain]
                            [--llm off|fallback|crosscheck] [--llm-model NAME] [--llm-timeout S] [--ocr]
python -m vericlaim results  [--out results]
python -m vericlaim evaluate [--out results]
python -m vericlaim.ai_eval build|run|report        # independent AI evaluation (see below)
```

`--llm` and `--ocr` are off by default (also settable with `VERICLAIM_LLM_MODE`,
`VERICLAIM_LLM_TIMEOUT`, `VERICLAIM_OCR=1`). `results` and `evaluate` always run
deterministically, without AI or OCR.

`process` accepts a claim file or a directory containing `claim.json` (sample
format) or `claims.json` (synthetic format, pick the claim with `--claim-id`). A
`policies.json` and a single `contracts/*.md` next to the claim file are used when
present. Examples:

```bash
python -m vericlaim process data/sample-claim
python -m vericlaim process data/synthetic-dataset --claim-id CLM-SYN-003
python -m vericlaim process data/synthetic-dataset --claim-id CLM-SYN-003 --json
python -m vericlaim process data/synthetic-dataset --claim-id CLM-SYN-001 --explain --out /tmp/out
python -m vericlaim process evaluation/demo-claims/ai-fallback --llm fallback --llm-timeout 180
python -m vericlaim process evaluation/demo-claims/ocr-scan --ocr
```

The summary shows claim id, extraction status, coverage, route, fraud risk and
score, eligible amount, reasons, cited evidence ids, cited clauses, the citation
check and the rule path; with `--llm`/`--ocr` it adds one status line per document
(model, fields verified/rejected, or OCR status, confidence and missing language
packs). It never prints document contents (estimate lines, descriptions);
`--explain` adds the decision explanation.

| Exit code | Meaning |
| ---: | --- |
| 0 | automatic decision (covered or not covered) |
| 10 | routed to a human (human review, fraud review, low-quality piece) |
| 20 | invalid input (missing or malformed claim, missing piece, invalid field, unknown policy) |
| 30 | processing failure (extraction failed, decision rejected by the citation gate, crash) |
| 2 | usage error |

## Demo interface (optional)

A Streamlit front end presents the pipeline output to the jury. It adds no
decision logic: every value comes from `vericlaim/view.py`, a presentation
adapter over the real `PipelineResult`. The core package and the CLI do not need
Streamlit.

```bash
pip install -r requirements-ui.txt
streamlit run app/streamlit_app.py            # http://localhost:8501
# direct links: /?page=claims   /?page=workspace&claim=CLM-SYN-003   /?page=new
#               /?page=workspace&claim=CLM-SYN-001&tab=ai   (opens the "Extraction & AI" tab)
```

| Page | Content |
| --- | --- |
| Dashboard | counts of processed claims, automatic decisions, human reviews and fraud reviews; recent claims; quick actions; status legend |
| Claims | searchable, status-filterable list; open any claim |
| Workspace | header (claim, incident, amount, policy, status); six-stage processing workflow; decision card; "Why" panel whose conclusions open to show each cited evidence (source, file and line, extracted values) and clause; "At a glance" facts; tabs Evidence, **Extraction & AI**, Policy clauses, Consistency & fraud, Photos, Review & audit trail |
| New claim | processing options (local model Off / Fallback / Crosscheck, default Off; OCR checkbox, default off) with a live availability check of Ollama and Tesseract; upload a claim JSON with its attachments (25 MB per file), or process a local claim folder; progress, success and error states |

The **Extraction & AI** tab states the decision boundary, shows the language-model
status per estimate (status, mode and trigger, model name, size, quantisation and
digest, duration, fields proposed / verified / rejected / disputed, whether a
handler must confirm), the OCR status per scanned PDF (status, engine, languages
used and missing, mean and per-page confidence, unreadable or low-confidence
warnings, human review required), and a table of **every extracted value** with its
extractor, source (text file, PDF text layer, Tesseract OCR, local model), exact
`file#page&line` reference, confidence and verification status, including
ambiguous, missing, disputed and rejected values with their reasons. The five kit
claims are always shown as processed deterministically; the dashboard never starts
a model call.

The workflow stages (claim received → document extraction → evidence validation →
policy assessment → fraud assessment → final decision) are each marked completed,
completed with issues, skipped or failed from the actual trace, the evidence
problems, the arbiter's rule path and the citation check. No stage is drawn by
hand and none claims a photo analysis. Codes are translated into readable labels;
the original codes remain under "Technical details". Colours: green covered,
red not covered, amber human review, plum fraud review. Every value inserted
into HTML is escaped. Screenshots of each page: `docs/screenshots/`; presenter's
script: `docs/DEMO_SCRIPT.md`.

## Results (`results/`)

| File | Content | Deterministic |
| --- | --- | --- |
| `<claim_id>/evidence-store.json` | assessed EvidenceStore the arbiter saw (official schema, no file paths) | yes |
| `<claim_id>/decision.json` | final decision, conclusions, rule path, citation validation report | yes |
| `<claim_id>/stages.json` | per-stage status (no timings) | yes |
| `summary.json` | one machine-readable row per claim | yes |
| `example-decision.json` | the format of `RESULTS_EXPECTATIONS.md` | yes |
| `metrics.json` | evaluation: official cases, deviations, perturbations, safety gates | yes |
| `runtime-report.json` | measured latency and library versions of the machine that ran it | **no** |

Claims: `CLM-SYN-001` … `CLM-SYN-004` and the demo claim `CLM-DEMO-001`, all
processed **without** AI or OCR. Tests
regenerate every deterministic file twice and require byte-identical output, and
require the committed files to match a fresh run. Runtime measurements live only in
`runtime-report.json`.

### Official cases (measured by `python -m vericlaim evaluate`)

| Case | Decision | Route | Fraud risk (score) | Amount | Clauses | Matches expected |
| --- | --- | --- | --- | ---: | --- | --- |
| CLM-SYN-001 | covered | automatic | low (0.00) | 1550 EUR | C-01, C-05 | yes |
| CLM-SYN-002 | undetermined | human_review | unknown (0.00, checks skipped) | – | C-03 | yes |
| CLM-SYN-003 | undetermined | fraud_review | high (0.80) | – | C-01, C-04 | yes |
| CLM-SYN-004 | not_covered | automatic | **unknown (0.00)** | 0 | C-02 | decision, route, clause: yes; fraud risk: **no** (expected low) |
| CLM-DEMO-001 | undetermined | human_review (invalid_input) | low (0.00) | – | C-03 | not in the expected set |

**Why CLM-SYN-004 reports an unknown risk.** The kit attaches to this
engine-failure claim (incident 2026-11-28) the same repair estimate as
CLM-SYN-001: body work on the left front wing and door, dated 2026-11-18. That
document describes another event. It is reported once, as a document
inconsistency (`estimate_unrelated_to_declared_event`), and nothing else is
derived from it: its 1850 EUR and its date belong to another repair, so comparing
them with this claim would count one fact several times and say nothing about the
engine failure. No document concerns the claimed damage, so no fraud check about
it can run: the honest band is `unknown`. `low` would mean "checked, found
nothing", which is not true here. The claim is refused under the exclusion clause
C-02 regardless, and the decision lists the inconsistency for audit.

History of this case: a first version printed `low` by overriding the band for
refused claims (removed: the label disagreed with the score); a second version
scored 0.80 / `high` by counting the unrelated estimate and its date as two fraud
signals (revised: both came from one fact, and neither concerned the claimed
damage).

From `results/metrics.json` (4 official cases; their labels were visible during
development, so this is **not** a held-out test):

| Measure | Value |
| --- | --- |
| decision / route accuracy | 4/4 / 4/4 |
| fraud-risk accuracy | 3/4 (CLM-SYN-004: unknown vs expected low, above) |
| required clause citations present | 4/4 |
| citations that exist in the store or contract | 22/22 |
| decisions passing the support check | 4/4 |
| EvidenceStore schema errors | 0 |
| human-review rate | 2/4 |
| stage failures | 0 |
| fraud "high" vs labels | tp 1, fp 0, fn 0, tn 3 (4 cases: not a meaningful rate) |
| cost per claim | 0 EUR (no external service) |

Latency is in `results/runtime-report.json`: on our laptop, mean 2.4 ms and p95 2.6 ms per claim over 20 runs. It varies between runs and machines.

Perturbations (15/15 behaved as specified) and safety gates (4/4 passed), all
built in a temporary copy of the kit:

| Perturbation | Observed |
| --- | --- |
| estimate file deleted | human_review, invalid_input, C-03 |
| photo replaced by a truncated PNG | human_review, low_quality |
| estimate replaced by binary junk | human_review, low_quality |
| incident date `2026-13-45` | human_review, invalid_input |
| estimate with two different totals | human_review, extraction_failed |
| estimate dated before the incident | fraud_review, C-04 |
| declared 5200 vs estimate 1850 | fraud_review, medium risk (one indicator) |
| declared 5200 and estimate dated before the incident | fraud_review, high risk (two corroborating indicators) |
| incident after the policy end | not_covered, C-01 |
| estimate written `1 850,00 €`, `18/11/2026` | covered, 1550 EUR |
| estimate without repaired parts | human_review, visual_confirmation_required |
| collision claim with an engine estimate | human_review, `repair_evidence_unrelated`, risk unknown |
| photo replaced by a dark 640x480 image | human_review, low_quality (too dark) |
| photo replaced by a 64x64 image | human_review, low_quality (too small) |
| "overnight / alleged" wording only | covered, 1550 EUR (no false flag) |

| Gate | Result |
| --- | --- |
| extraction-stage store (fraud/consistency not assessed) | refused, human review |
| fabricated evidence id | rejected, `citation_invalid`, human review |
| clause outside the verified contract | rejected, `citation_invalid` |
| arbiter run after deleting every raw file | identical decision |

## AI and OCR (optional, local, off by default)

| Aid | What it does | When it runs |
| --- | --- | --- |
| Local LLM (`vericlaim/llm/`) | `qwen3.5:4b` via Ollama on `127.0.0.1` only (other hosts are refused), JSON-schema output, temperature 0. It proposes total, currency, date, repaired parts, damage zone and reference **for repair estimates only**, each with a verbatim quotation. | `--llm fallback`: only when the rules miss the total, the date or the zone. `--llm crosscheck`: on every estimate (slow). Default `off`. |
| Tesseract OCR (`vericlaim/ocr.py`) | `pdftoppm` + `tesseract` subprocesses (argument lists, per-page timeout, 10-page limit, temporary files removed). Rebuilds the text line by line with word confidences, so page and line references stay exact. | `--ocr`: only for a PDF whose text layer has fewer than 20 letters or digits. Default off. |

**Safety rules around both aids** (tested in `tests/test_llm_extraction.py`,
`tests/test_ocr.py`, `tests/test_ui_ai.py` and the AI evaluation's safety suite):

- **Verification of LLM values.** A value is kept only if its quotation is one
  verbatim line of the document and the value can be re-read from it by the same
  deterministic parsers (amounts need a euro marker; a total quoted from a pre-tax,
  VAT, subtotal, deposit or discount line is rejected; dates must parse to the same
  ISO date; zones and parts must appear in the quotation; references must match the
  format verbatim). Anything else is **rejected** and shown with its reason.
- **Separate evidence.** LLM values are separate evidences (`extraction_method:
  llm-verified`, `amount_role: estimate_ai`, `ai_*` attributes) with confidence
  **0.6**; OCR-read values are marked `tesseract_ocr` with confidence at most
  **0.65**. Every decision rule and the fraud checks need 0.7 or more, so neither can
  approve a claim, create or remove a fraud signal, or set a payable amount.
- **Human review.** A disagreement between the rules and the LLM is an
  `extraction_failed` evidence; a usable OCR text is a `needs_human_review`
  evidence. Both send the claim to a handler through rule R1. The arbiter, the
  EvidenceStore validation and the citation gate are unchanged.
- **Failures are statuses.** Model unavailable, timeout, invalid output, missing
  `tesseract`/`pdftoppm`, missing language pack, unreadable scan: recorded as
  evidence, and the pipeline continues with the deterministic extraction.
- **Untrusted text.** Document and OCR text is data: the prompt says so, and the
  verifier, not the model, decides what is kept. A prompt-injection line in an
  estimate cannot change the decision (tested with the real model and with a
  simulated fully fooled model).
- **Confidence is not a probability.** The model gives no confidence; 0.6 and
  0.65 are fixed policy values chosen to sit below the decision thresholds.

**Environment observed on our laptop** (Ryzen 5 PRO 5650U, 16 GB RAM, CPU only):
`qwen3.5:4b` Q4_K_M (3.3 GB on disk, 3.1 GB in memory), Ollama 0.32.15, Tesseract
5.3.4 with the **English language pack only** (`fra` is not installed, so French
scans are read with the English model and accents can be lost). Measured LLM
latency: about 95–100 s for a cold first call, median 42 s warm. The default
timeout is 90 s, so a cold first call can time out (it then falls back to the
rules); set `--llm-timeout 180` or warm the model first.

### Independent AI evaluation

`python -m vericlaim.ai_eval build|run|report` builds a labelled set, runs every
method through the production code and writes `evaluation/ai-results/ai-eval-results.json`
and [`docs/AI_EVALUATION.md`](docs/AI_EVALUATION.md) (every number generated from
the results file). The set has **34 synthetic documents written by the team**
(21 text estimates, 13 scanned PDFs, French and English), separate from the
official cases; each expected value is tied to its page and line, and a value is
correct only if it is taken from the right line.

| Text estimates (84 field values) | Correct | Wrong | Missed | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rules only | 72 | 0 | 4 | 100% | 94.7% |
| Rules + LLM fallback | 74 | 1 | 1 | 98.7% | 97.4% |
| Rules + LLM crosscheck | 74 | 1 | 1 | 98.7% | 97.4% |

Scanned PDFs: clean, multi-page, low-resolution and slightly rotated scans read with
a character error rate of 0–4.4% and exact page/line references (34/34); heavy
salt-and-pepper noise or blur makes OCR fail, which is detected (no value emitted).
Safety suite: 13/13 cases passed. These are observations on a small synthetic set
written by the authors of the extractors: **not** real-world accuracy and not
statistically significant. Details and limitations are in the report.

## How to read the fraud score

Three levels are kept apart:

| Level | What it is | Effect |
| --- | --- | --- |
| Document inconsistency | the pieces disagree: a quote for another event, two different quotes, a declared amount below the quote | reported and cited, **never counted** as fraud: an honest mistake explains it as well as bad faith |
| Suspicious indicator | a recognised fraud pattern about the **claimed** damage | counted in the score |
| Supported suspicion | at least two independent strong indicators that converge | the only way to reach `high`; justifies a fraud investigation (C-04), still not proof |

| Suspicious indicator | Strength | Weight |
| --- | --- | ---: |
| declared amount above the estimate for the claimed damage by more than 20 % (inflation) | strong | 0.40 |
| repair document for the claimed damage dated before the incident (pre-existing damage) | strong | 0.40 |
| claim declared before the incident date | strong | 0.40 |
| claim declared more than 30 days after the incident | weak | 0.10 |

`fraud_score = min(1, sum of indicator weights)`. The band is a function of the
score alone, computed in one place (`vericlaim/fraud.py: risk_level`), and no rule
overrides it:

| Band | Condition | Meaning |
| --- | --- | --- |
| high | score ≥ 0.80 | two or more strong indicators corroborate each other |
| medium | 0.40 ≤ score < 0.80 | one strong indicator, not corroborated |
| low | score < 0.40, every check ran | checked, nothing suspicious found |
| unknown | score < 0.40, a check could not run | missing piece, or no document concerns the declared damage |

A document about another event is reported once and excluded from the amount and
date comparisons, so one fact is never counted twice. Never indicators: a missing
or unreadable piece (C-03), wording in the description. Each decision carries
`fraud_risk_basis`, the sentence explaining its band. Routing is separate from the
band: any strong indicator sends a payable claim to fraud review (C-04 names
material contradictions of dates and amounts), and the band tells the investigator
how corroborated the suspicion is.

## Visual evidence

This version has **no validated damage model**. The two local vision-language
models we tested (llava:7b, qwen3.5:4b) both inverted damage presence on simple
renders, so none is used; the optional language model reads repair estimates only,
never photos. Each readable photo becomes an evidence that records:

- format and dimensions; for raster images, mean luminance and an edge-variance
  detail measure, with sanity thresholds: too small (shortest side < 200 px), too
  dark, overexposed, near-uniform. These are not a calibrated quality model;
- `visual_status`: `not_analysed` (usable, content not interpreted) or `unusable`
  (failed a quality check → `low_quality`, human review);
- `damage_assessment: not_performed`. Image evidence never carries
  `damage_present` or `severity`, so it can never support a damage conclusion.

SVG illustrations are vector drawings: their dimensions are read, raster quality
checks do not apply, and their `<title>`/`<desc>`/`<text>` content is never read.

An automatic approval therefore needs **documentary** proof of damage: a repair
estimate that names repaired parts compatible with the declared peril (rule R7).
Otherwise the claim goes to a human with the reason `visual_confirmation_required`,
and the decision shows the photos as unanalysed. Every decision carries
`visual_check` (`no_images`, `not_analysed` or `unusable`). CLM-SYN-001 is approved
on its estimate ("aile avant gauche et portiere avant gauche"), and its
explanation states that the photo was not analysed and not used as proof.

### Future work: a damage-detection model (investigated, not included)

We investigated a dedicated damage detector (2026-12-10) and chose **not** to ship one:

- **VehiDE** ([Kaggle](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection);
  Hoang et al., *J. Inf. Telecommun.* 2024, doi:10.1080/24751839.2024.2367387) is available: Apache 2.0 as stated
  on Kaggle, 2.35 GB, 11,621 training + 2,324 validation images, VIA polygon annotations of damage *type*
  (dent, scratch, broken glass, lost part, punctured, torn, broken light). No vehicle-part or severity labels.
  The Kaggle uploader is not one of the paper's authors, so the licence chain is unconfirmed.
- **No pretrained damage model with a verified licence** was found: the public VehiDE/YOLO checkpoints have no
  licence or no documented training data, and CarDD weights are not published.
- **Hardware**: a nano YOLO segmentation model runs at ≈1 s per image on our CPU (measured), but training on
  CPU is not feasible and a free-GPU training run (≈4–6 h) did not fit the deadline. A third-party report gives
  mask mAP50 0.43 for such a model on VehiDE (0.23 on scratches), so most outputs would still need a human.
- **Planned integration** if a licensed model is trained: off by default; ONNX weights with a pinned hash
  (no pickle loading); one evidence per detection (image, class, score, region, model identity) capped below the
  0.7 decision threshold; any uncertainty or conflict with the estimate → human review. The arbiter, rule R7 and
  the citation gate stay unchanged: a vision model never approves or rejects a claim.

## Architecture

```text
claim file ─► ingest ─► attachment check ─► form | estimate | image | policy | contract agents
                                                   │      estimate agent (optional, off by default):
                                                   │        PDF without text layer ─► Tesseract OCR
                                                   │        rules miss a field ─► local LLM ─► verifier
                                                   │
                                                   ▼
                                 EvidenceStore (fraud/consistency: assessed=false)
                                                   │
                                  consistency auditor ─► fraud aggregator
                                                   │
                                     blind view (file paths removed)
                                                   │
                                blind arbiter (store + verified clause ids)
                                                   │
                         citation gate (existence + support) ─► decision
                                    └─ rejected ─► citation_invalid, human review
```

| Module | Role |
| --- | --- |
| `vericlaim/schemas.py` | Pydantic EvidenceStore mirroring `contracts/evidence-store.schema.json`; unique ids, finite confidence |
| `vericlaim/ingest.py` | both official claim formats; every field keeps its JSON pointer |
| `vericlaim/attachments.py` | missing / unsupported / unreadable / empty / outside-folder pieces |
| `vericlaim/agents/` | form, repair estimate (FR/EN amounts and dates, file and line), image (format, size, quality), policy record, contract clauses |
| `vericlaim/consistency.py` | estimate relevance, amount and date contradictions, each citing both sides |
| `vericlaim/fraud.py` | weighted signals, the single risk-band function and its basis |
| `vericlaim/arbiter.py` | ordered rules R0–R8; clause roles read from the contract evidence |
| `vericlaim/citations.py`, `decision.py` | citation existence and support validation; the decision gate |
| `vericlaim/pipeline.py`, `cli.py`, `results.py`, `evaluate.py` | orchestration and outputs |
| `vericlaim/llm/` | optional local LLM: Ollama provider (loopback only), extraction schema and prompt, verifier, AI evidence |
| `vericlaim/ocr.py` | optional Tesseract OCR with page/line provenance and failure statuses |
| `vericlaim/view.py`, `app/streamlit_app.py` | presentation adapter and demo interface (no decision logic) |
| `vericlaim/ai_eval/` | independent AI evaluation: dataset builder, scoring, runner, report |

Arbiter rules, first decisive answer wins: R0 refuse unassessed / non-blind input ·
R1 any extraction or quality problem → human review · R2 excluded peril or missing
coverage → not covered · R3 outside the policy period → not covered · R4 no repair
estimate → human review · R5 strong suspicious indicator or score ≥ 0.80 → fraud review
· R6 non-conclusive signal or key evidence below 0.7 → human review · R7 damage not
documented by the estimate (no parts named, parts not recognised, or an estimate about
another event) → human review · R8 covered, eligible = estimate −
deductible (never below 0).

## Answers to the defense questions

- **Deterministic vs probabilistic.** The decision path is deterministic: regex
  extraction, rule-based audit, weighted fraud signals, ordered arbiter rules, and
  pixel statistics for photo quality. The optional language model and OCR only add
  candidate evidence below the decision thresholds; disagreement or OCR text sends
  the claim to a human. No vision model is used.
- **How the arbiter is kept from raw pieces.** `decide(store, clause_ids)` is its
  whole interface; it refuses a store that still carries file paths, the arbiter
  modules import nothing able to read files (checked by a test), and a test deletes
  every raw file and gets the identical decision.
- **How an invented citation is detected.** The gate checks every citation against
  the store and the verified clause set, and each stated conclusion against the
  attributes of the evidence it cites. A failure replaces the decision with
  `citation_invalid` / human review and keeps the rejected decision for audit.
- **What must go to a human.** Any missing, unreadable, low-quality or unextractable
  piece; an invalid form field; an unknown policy; a peril the contract has no
  clause for; no repair estimate; damage not documented by the estimate; a material
  contradiction (fraud review); a non-conclusive inconsistency or key evidence below
  0.7 confidence; a store not fully assessed; an estimate read by OCR; a disagreement
  between the rules and the local model.
- **What was measured and what was not.** See `results/metrics.json`, including its
  `not_measured` list, and the limitations below.

## Limitations

1. **Photo content is not analysed.** Photos are checked for format, size and basic
   quality only. A usable photo that contradicts the declared damage is not
   detected; decisions rely on the repair estimate and say so.
2. **No held-out evaluation of the decisions.** The 4 official cases were visible
   during development; the perturbations are our own variants of those cases. The
   AI evaluation set is separate but **synthetic and small** (34 documents written
   by the team); it measures behaviour on those scenarios, not real-world accuracy.
3. **CLM-SYN-004 fraud risk differs from the expected label** (unknown vs low), for
   the documented reason above.
4. **Fraud weights and thresholds** (indicator weights 0.40 / 0.10, bands at 0.40 and
   0.80, 20 % gap, 30 days) and the photo quality thresholds are set by hand and
   justified by reasoning, not measured on a benchmark. Indicator independence is
   assumed for the four indicators, not tested statistically.
5. **Estimate relevance uses a small part vocabulary** (door, wing, bumper, mirror,
   glass, lock, engine). Parts outside it give "unknown", which blocks automatic
   approval (R7) but raises no fraud signal.
6. **Clause roles come from title keywords** (English/French). A contract worded
   differently fails safely to human review; there is no free-text retrieval.
7. **Theft and glass claims always go to review**: the contract has no clause for them.
8. **Cross-claim reuse is not checked**: the same estimate file appears in three
   claims; its hash is recorded but not compared across claims.
9. **OCR is optional and limited.** Off by default; only the English Tesseract
   pack is installed here (French read with the English model); no denoising, so
   noisy scans fail (detected, no value taken); a scanned estimate always goes to a
   handler.
10. **Confidence** is the lowest confidence among the cited evidence, not a
    calibrated probability.
11. **The demo interface is a viewer**: it does not edit claims, has no login, is meant to run locally, and cannot record a handler's confirmation of an AI or OCR value.
12. **The local LLM is slow and partial.** 40–100 s per estimate on our CPU; it reads
   repair estimates only; on the evaluation set it once proposed a balance-due line
   instead of the VAT-inclusive total (accepted by the verifier, kept below the
   decision threshold, flagged for confirmation). Its values never decide.
13. **Disagreement detection was not triggered by the real model** on the
   evaluation set (all 102 fields both methods answered agreed); it is exercised by
   tests and by a simulated fooled model.
14. **A disagreement can re-label a fraud review as a human review** (rule R1 runs
   before R5); the fraud score is kept and shown, and a person handles the claim.

## Data and licences

Only synthetic data is used: the kit data and the team's own synthetic evaluation
documents (`evaluation/`). No personal data, no secrets, no external dataset.
Optional local tools, not bundled: Ollama with `qwen3.5:4b` (model licence: see the
model's page in the Ollama library) and Tesseract OCR (Apache 2.0). No document
leaves the machine. VehiDE was investigated but not downloaded (see Future work).
