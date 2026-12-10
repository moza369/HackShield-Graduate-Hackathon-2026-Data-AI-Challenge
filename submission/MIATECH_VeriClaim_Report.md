---
title: "VeriClaim — Traceable Automobile Claim Triage"
subtitle: "HackShield Graduate Hackathon 2026 · Data & AI Challenge · Team MIATECH"
date: "December 2026"
---

# 1. Team information

| Item | Value |
| --- | --- |
| Team name | MIATECH |
| Project | VeriClaim |
| Member 1 | Mohamed Zahir — e-mail: mohamed.zahir@ump.ac.ma |
| Member 2 | Mohammed Boujaada — e-mail: mohammed.boujaada@ump.ac.ma |
| Repository | the team's GitHub fork of the challenge repository, branch `BRANCH_MIATECH` |
| Main documentation | `README.md` (entry point), `MIATECH.md` (full technical documentation) |

# 2. Project description

VeriClaim turns an automobile insurance claim file (claim form, photos, repair
estimate, policy record and contract) into a **decision proposal that a claims
handler can verify**: covered, not covered, or undetermined; a route (automatic,
human review, fraud review); an explainable fraud-risk score; and, for every
conclusion, the evidence identifiers and contract clauses that justify it.

Design principles, all implemented and tested:

- **Deterministic decisions.** Extraction, consistency checks, fraud scoring and the
  decision rules are code, not model output. The same file always gives the same
  decision.
- **Evidence first.** Every specialist writes structured evidence to an EvidenceStore
  that follows the official contract `contracts/evidence-store.schema.json`.
- **Blind arbiter.** The decision is taken from the EvidenceStore alone; the arbiter
  never reads the raw files.
- **Verified citations.** Every cited identifier must exist and must support the
  conclusion it is attached to; otherwise the decision is rejected and the claim goes
  to a person.
- **Doubt goes to people.** Missing, unreadable, ambiguous or suspicious files are
  routed to human or fraud review; the system never accuses and never invents a value.
- **Optional local AI, never decisive.** A local language model (qwen3.5:4b via
  Ollama) and Tesseract OCR can *propose* extra evidence. Both are **off by default**,
  run on the local machine only, and cannot approve a claim.

# 3. Implemented architecture and workflow

```text
claim file ─► ingest ─► attachment check ─► form | estimate | image | policy | contract agents
                                                   │   estimate agent, optional (off by default):
                                                   │     PDF without text layer ─► Tesseract OCR
                                                   │     rules miss a field     ─► local LLM ─► verifier
                                                   ▼
                              EvidenceStore (fraud/consistency: assessed = false)
                                                   │
                               consistency auditor ─► fraud aggregator
                                                   │
                                  blind view (file paths removed)
                                                   │
                             blind arbiter (rules R0–R8, store + verified clause ids)
                                                   │
                       citation gate (existence + support) ─► decision
                                  └─ rejected ─► citation_invalid, human review
```

| Component | File(s) | Role |
| --- | --- | --- |
| EvidenceStore schema | `vericlaim/schemas.py` | Pydantic models mirroring the official JSON Schema field for field; unique ids, bounded confidence |
| Ingestion | `vericlaim/ingest.py` | both official claim formats; every field keeps its JSON pointer |
| Attachment check | `vericlaim/attachments.py` | missing, unsupported, unreadable, empty or out-of-folder pieces |
| Specialists | `vericlaim/agents/` | form; repair estimate (French/English amounts and dates, file and line); image (format, size, basic quality); policy record; contract clauses |
| Consistency auditor | `vericlaim/consistency.py` | estimate relevance, amount and date contradictions, each citing both sides |
| Fraud aggregator | `vericlaim/fraud.py` | weighted indicators, one risk-band function and its written basis |
| Blind arbiter | `vericlaim/arbiter.py`, `vericlaim/blind.py` | ordered rules R0–R8 on the blind store |
| Citation gate | `vericlaim/citations.py`, `vericlaim/decision.py` | existence and support validation; rejection to `citation_invalid` |
| Orchestration and outputs | `vericlaim/pipeline.py`, `cli.py`, `results.py`, `evaluate.py` | CLI, result files, official evaluation |
| Optional local LLM | `vericlaim/llm/` | Ollama provider (loopback only), extraction schema and prompt, verifier, AI evidence |
| Optional OCR | `vericlaim/ocr.py` | Tesseract with page/line provenance and failure statuses |
| Demo interface | `vericlaim/view.py`, `app/streamlit_app.py` | presentation only, no decision logic |
| AI evaluation | `vericlaim/ai_eval/` | dataset builder, scoring, runner, report generator |

**Decision rules (first decisive rule wins).** R0 refuse a store that is not assessed
or not blind · R1 any extraction or quality problem → human review · R2 excluded peril
or missing coverage → not covered · R3 incident outside the policy period → not
covered · R4 no repair estimate → human review · R5 strong suspicious indicator or
score ≥ 0.80 → fraud review · R6 non-conclusive signal or key evidence below 0.7
confidence → human review · R7 damage not documented by the estimate → human review ·
R8 covered, eligible amount = estimate − deductible (never below 0).

**Contract clauses.** The contract agent parses the Markdown contract into clauses
(C-01 … C-05) and assigns their roles (coverage, exclusion, evidence requirement,
fraud review, deductible) from title keywords. Only clause ids found in the verified
contract can be cited.

**Error states** follow `ARCHITECTURE.md`: `invalid_input`, `low_quality`,
`extraction_failed`, `citation_invalid`, `needs_human_review`.

**Interfaces.** A command line (`python -m vericlaim process | results | evaluate`)
and an optional Streamlit interface (dashboard, claim list, claim workspace with six
tabs, new-claim processing with AI/OCR options defaulting to off).

# 4. Datasets used and their sources

| Data | Source | Used for | Size |
| --- | --- | --- | --- |
| Synthetic claim pack | supplied by the organisers: `data/synthetic-dataset/` (claims, policies, contract, expected results) | development and the official four-case evaluation | 4 claims |
| Sample claim | supplied by the organisers: `data/sample-claim/` | demonstration and input-error example (`CLM-DEMO-001`) | 1 claim |
| Perturbed variants | generated by the team in a temporary copy of the kit by `vericlaim/evaluate.py` | robustness tests | 15 variants |
| AI extraction evaluation set | **written by the team**, `evaluation/ai-dataset/` with `labels.json` | evaluation of regex, LLM and OCR extraction | 34 documents (21 text estimates, 13 scanned PDFs) |
| Demo claims | **written by the team**, `evaluation/demo-claims/` (reuse evaluation documents T02 and S02) | UI demonstration of the AI and OCR aids | 2 claims |

All data is synthetic; no personal data is used or stored. The kit files in
`contracts/` and `data/` were **not modified**.

**Recommended but not used.** The starter documentation recommends VehiDE
(Kaggle, Apache 2.0 as stated on the page) and lists CarDD and others. VehiDE was
**investigated but not downloaded, trained on or used**: no pretrained damage model
with a verified licence was found and CPU-only training did not fit the schedule
(see `MIATECH.md`, "Future work"). No external dataset is used.

# 5. Models, algorithms and technologies

| Area | Technique |
| --- | --- |
| Language and libraries | Python 3 (tested on 3.12.3); Pydantic, jsonschema, pypdf, Pillow, defusedxml; pytest; Streamlit (optional UI) |
| Document extraction | deterministic regular-expression parsers for French and English amounts, dates, damaged parts and references; each value keeps file and line |
| Contract retrieval | Markdown clause parsing with keyword-based role assignment (no vector search) |
| Photos | format and dimension checks; raster luminance and edge-variance thresholds for "too small / too dark / overexposed / near-uniform". **No damage recognition** |
| Fraud | rule-based indicators with hand-set weights (strong 0.40, weak 0.10); bands high ≥ 0.80, medium ≥ 0.40, low only when every check ran, otherwise unknown |
| Decision | ordered rules R0–R8 and a citation gate |
| Optional LLM | `qwen3.5:4b` (4.2 B parameters, Q4_K_M) through Ollama on `127.0.0.1`, temperature 0, fixed seed, JSON-schema output. Proposes estimate fields with a verbatim quotation; a verifier re-reads each value from its quote with the same deterministic parsers |
| Optional OCR | Tesseract 5.3.4 via `pdftoppm` + `tesseract` subprocesses; line-level text with word confidences and page/line provenance |
| Cloud services | none; no API key |

**Confidence values are fixed policy levels, not calibrated probabilities**: an
LLM-proposed value is stored at 0.6 and an OCR-read value at most 0.65, both below
the 0.7 that every decision rule requires. The decision confidence is the lowest
confidence among the cited evidence.

# 6. Modifications made to the starter project

The starter kit contained documentation, the EvidenceStore contract and synthetic
data, and no implementation. The team:

- **added** the `vericlaim/` package (pipeline, agents, arbiter, citation gate,
  optional LLM and OCR, AI evaluation), `app/` (Streamlit interface), `tests/`,
  `results/` (official outputs and metrics), `evaluation/` (AI evaluation set, results
  and demo claims), `docs/` (`AI_EVALUATION.md`, `DEMO_SCRIPT.md`, screenshots),
  `MIATECH.md`, `pyproject.toml`, `requirements.txt`, `requirements-ui.txt`,
  `.streamlit/config.toml`, and this report in `submission/`;
- **modified** `README.md` (a pointer block for the team's submission) and `.gitignore`
  (ignores the local `.venv/`);
- **did not modify** `contracts/`, `data/` or the organisers' documents.

# 7. Test cases and experimental protocol

Four kinds of evidence are kept separate:

| Kind | What it is | Command |
| --- | --- | --- |
| A. Official four-case evaluation | the four supplied claims against `expected-results.json`; schema validation of every store against the official JSON Schema; 15 perturbations; 4 safety gates | `python -m vericlaim evaluate` → `results/metrics.json` |
| B. Synthetic AI extraction evaluation | 34 team-written documents; regex, LLM fallback, LLM crosscheck, LLM alone and OCR scored against labels; 13 safety cases | `python -m vericlaim.ai_eval build \| run \| report` → `evaluation/ai-results/ai-eval-results.json`, `docs/AI_EVALUATION.md` |
| C. Unit and integration tests | 488 tests (pytest) | `python -m pytest -W error` |
| D. Manual UI demonstration | scripted walkthrough, not a measurement | `docs/DEMO_SCRIPT.md` |

**Protocol for A.** The four official cases were **visible during development**, so
they are a development check, **not a held-out test**. Perturbations are built in a
temporary copy of the kit (deleted estimate, truncated photo, binary junk, impossible
date, two totals, backdated estimate, inflated amount, both, incident after the
policy end, French number formats, estimate without parts, unrelated estimate, dark
photo, tiny photo, suspicious wording only). Safety gates: an unassessed store, a
fabricated evidence id, a clause outside the contract, and the arbiter run after every
raw file is deleted. The perturbations all start from CLM-SYN-001 and their expected
outcomes were set by the team. Deterministic result files are regenerated in tests and must
match the committed ones byte for byte.

**Protocol for B.** Each document is a distinct scenario (layout, language,
difficulty). Expected values are declared with the text and located by page and
line; a value is correct only if it is right **and** taken from the right line. Gold
kinds: value, absent (correct output: nothing), ambiguous (correct output: nothing or a
human flag). The LLM is called once per document and its answer replayed for the
fallback mode (same prompt, temperature 0, fixed seed; determinism re-checked on 3
documents). Two scans (S12, S13) were added after a first regex/OCR dry run showed
that S05/S06 tested heavy noise rather than slight distortion; this is disclosed.

# 8. Results and evaluation metrics

## 8.1 Official four-case evaluation (`results/metrics.json`)

| Case | Expected | Decision | Route | Fraud risk (score) | Amount | Clauses | Match |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| CLM-SYN-001 | covered, automatic, low | covered | automatic | low (0.00) | 1 550 EUR | C-01, C-05 | yes |
| CLM-SYN-002 | human review, C-03 | undetermined | human review | unknown (0.00) | – | C-03 | yes |
| CLM-SYN-003 | fraud review, C-04 | undetermined | fraud review | high (0.80) | – | C-01, C-04 | yes |
| CLM-SYN-004 | not covered, C-02, low | not covered | automatic | **unknown (0.00)** | 0 EUR | C-02 | decision, route, clause yes; **risk no** |

| Metric | Value |
| --- | --- |
| Decision accuracy | 4/4 |
| Route accuracy | 4/4 |
| Fraud-risk accuracy | 3/4 (CLM-SYN-004, see 9.2) |
| Required clause citations present | 4/4 |
| Citations existing in the store or contract | 22/22 |
| Decisions passing the citation gate (support check) | 4/4 |
| EvidenceStore schema errors (official JSON Schema) | 0 |
| Stage failures | 0 |
| Perturbations behaving as specified | 15/15 |
| Safety gates passed | 4/4 |

## 8.2 Synthetic AI extraction evaluation (`docs/AI_EVALUATION.md`)

Text estimates, all 84 field values (21 documents × 4 fields; 76 have a printed value,
8 should be empty). Precision = correct ÷ values emitted; recall = correct ÷ fields
with a printed value.

| Method | Correct | Wrong value | False value | Missed | Correctly empty | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rules only (baseline) | 72 | 0 | 0 | 4 | 8/8 | 100% | 94.7% |
| Rules + LLM fallback | 74 | 1 | 0 | 1 | 8/8 | 98.7% | 97.4% |
| Rules + LLM crosscheck | 74 | 1 | 0 | 1 | 8/8 | 98.7% | 97.4% |
| LLM verified values alone | 67 | 1 | 3 | 8 | 5/8 | 94.4% | 88.2% |

Scanned PDFs (OCR uses the English model; the French pack is not installed):

| Subset | Method | Correct | Wrong | Missed | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| French scans (32 fields) | rules only, and every LLM mode | 22 | 0 | 8 | 100% | 73% |
| English scans (20 fields) | rules only | 12 | 1 | 7 | 92% | 60% |
| English scans (20 fields) | rules + LLM fallback or crosscheck | 13 | 1 | 6 | 93% | 65% |

OCR quality (13 scans): 10 read with status `ok`, 3 returned `empty_output` and
emitted no value (S05 and S06, heavy salt-and-pepper noise; S08, heavy blur). Among
the 10 readable scans, character error rate was 0–4.4% for 9 (clean, multi-page,
low-resolution, rotated without noise) and **22.6% for S12** (rotated with light noise).
Page and line references were exact for all 34 values whose number was right.

Regex/LLM disagreement (crosscheck): 102 fields were answered by both methods, all
agreed and all were right; **the disagreement flag was never triggered by the real
model** in this run. It is exercised by unit tests and by a simulated fooled model.

AI safety suite: **13/13 cases passed** (no new or different automatic decision,
unchanged fraud score and risk, valid citations, an attacker's amount never payable),
including a real-model prompt injection, an injected fake total, a fully fooled model,
fabricated totals, wrong date or part, model unavailable, timeout, malformed output, an
OCR misread and a real OCR + real model run.

**These are observations on a small synthetic set written by the authors of the
extractors. They are not real-world accuracy and carry no statistical significance.**

## 8.3 Unit and integration tests

`python -m pytest -W error` on the current working tree: **488 passed, 0 failed, 0
skipped** (Python 3.12.3, Linux, Tesseract available). Tests needing Streamlit or
Tesseract skip cleanly when those are absent; one byte-for-byte rebuild test skips,
with its reason, when the font, Pillow or FreeType version differs from the build
environment.

# 9. Examples of correct predictions, errors and false positives

## 9.1 Correct predictions

Official cases (expected outcomes from `data/synthetic-dataset/expected-results.json`):

| Case | Expected | Actual | Evidence behind the outcome |
| --- | --- | --- | --- |
| CLM-SYN-001 | covered, automatic, low risk, cite C-01 and C-05 | covered, automatic, low (0.00), eligible 1 550 EUR, C-01 + C-05 | estimate line 5 `Montant total TTC: 1850 EUR` (`ev-pdf-repair-estimate-amount`) − 300 EUR deductible (`ev-policy-deductible`, C-05); the photo is stated as not analysed and not used as proof |
| CLM-SYN-002 | human review, cite C-03 | undetermined, human review, C-03 | no repair estimate attached: no amount is invented; risk *unknown* because two checks could not run; a missing piece is not treated as fraud |
| CLM-SYN-003 | fraud review, contradictions reported, cite C-04 | undetermined, fraud review, high (0.80), C-01 + C-04 | declared 9 800 EUR vs estimate 1 850 EUR, and estimate dated 2026-11-18 before the 2026-11-25 incident; routed to an investigator, not refused |
| CLM-SYN-004 | not covered, cite C-02, low risk | not covered, automatic, C-02 (decision correct; risk band differs, see 9.2) | declared peril `mechanical_failure`, excluded by C-02 |

AI extraction (team's synthetic set): on **T02** ("Reste à payer") and **T04** (total on
the line after its label) the rules found no total; the LLM fallback proposed the right
total from the right line, verified against a verbatim quote, stored at confidence 0.6;
the claim still goes to a handler.

## 9.2 Errors and deviations

- **CLM-SYN-004 fraud risk: unknown instead of low.** The kit attaches to this
  engine-failure claim the repair estimate of CLM-SYN-001 (body work, another event).
  It is reported once as a document inconsistency and not used for fraud checks, so no
  check about the claimed damage can run: the band is *unknown*. Reporting *low* would
  mean "checked, found nothing", which is not true. Decision, route and clause (C-02)
  are correct. Earlier versions printed *low* by overriding the band, then *high* by
  counting the unrelated estimate twice; both were removed.
- **T15 — wrong extracted amount (LLM).** The rules missed the total because of the
  label "Total (incl. VAT)". The LLM proposed the "Balance due" line, **980.40**, instead
  of the VAT-inclusive total **1 180.40**. The verifier accepted it (a balance line is not
  an excluded label, and on T02 "Reste à payer" *is* the total). In fallback and
  crosscheck mode this is the only wrong value; it is stored at confidence 0.6, cannot
  set a payable amount, and the claim is flagged for a handler's confirmation.
- **S12 — wrong reference (rules on OCR text).** On the lightly noisy, rotated English
  scan, the rules read the reference as "APP-". The LLM's own reading was rejected by
  the verifier.
- **Missed values.** Rules only missed 4 text fields (recall 94.7%) and 15 scan fields;
  missed values are never filled in by guesswork.

## 9.3 False positives

- **Fraud: no false positive was observed, but no false-positive rate was measured.**
  Among the 4 official cases, the high-risk flag gives tp 1, fp 0, fn 0, tn 3. Among the
  15 perturbations (variants of CLM-SYN-001 whose expected outcomes were set by the team),
  none of the 12 variants without an expected fraud signal was sent to fraud review;
  for example "suspicious wording only" ("overnight", "alleged") stays covered with low
  risk. Three negative official cases and twelve team-designed variants are far too few
  to estimate how often real legitimate claims would be flagged.
- **Decisions: no false automatic approval was observed** in the official cases or the
  perturbations; every claim the team expected a person to see was routed to one.
- **Extraction: observed false values exist, in an evaluation-only mode.** The LLM used
  alone (not a production mode) emitted 3 values where the correct answer was "nothing",
  each time picking one of two contradictory values (T11, T13, T19). In the production
  fallback and crosscheck modes the rules' refusal of ambiguous values takes precedence,
  so these values do not reach the store. The production wrong value is T15 (9.2).

# 10. Fraud-detection performance

Fraud scoring is rule-based and explainable, not a trained model. Indicators about the
**claimed** damage: declared amount more than 20% above the estimate (strong, 0.40);
estimate dated before the incident (strong, 0.40); claim declared before the incident
(strong, 0.40); claim declared more than 30 days after the incident (weak, 0.10).
`fraud_score = min(1, sum of weights)`. Document inconsistencies (another event's
estimate, two quotes, a declared amount below the quote) are reported but never counted.
Any strong indicator routes a payable claim to fraud review (C-04); a high band
requires two corroborating strong indicators.

**Indicators are not proof.** A fraud score is a reason for an investigator to look,
following clause C-04 ("a fraud signal is not, by itself, proof of fraud"). The system
never refuses a claim for fraud and never labels anyone fraudulent: its only fraud
outcome is the route `fraud_review`.

Measured on the official cases: risk band correct 3/4 (CLM-SYN-004 deviation);
high-risk flag tp 1, fp 0, fn 0, tn 3, i.e. one fraud-labelled case found and three
non-fraud cases not flagged. Measured on the team's perturbations: one indicator → medium (backdated estimate; inflated amount), two →
high (inflated and backdated), consistent documents with suspicious wording → low.
**Weights and thresholds are set by hand**, not fitted; precision and recall cannot be
estimated meaningfully from four labelled cases, and no fraud dataset was used.

# 11. Decision accuracy and human-review rate

| Measure | Value |
| --- | --- |
| Decision accuracy, official cases | 4/4 |
| Route accuracy, official cases | 4/4 |
| Claims routed to a person, official cases | 2/4 (CLM-SYN-002 human review, CLM-SYN-003 fraud review) |
| Claims routed to a person, perturbations | 12/15 (the 3 automatic ones: incident after policy end → not covered; French number formats → covered; suspicious wording only → covered) |
| Decisions without a valid citation | 0 |

**Denominators.** The official figures are counts over **4 cases**: one case is 25
percentage points, so no rate or confidence interval is claimed, and the labels were
visible during development. "Routed to a person" counts both human review and fraud
review; it is the `human_review_rate` of 0.5 in `results/metrics.json`. The 15
perturbations are variants of CLM-SYN-001 built by the team, checked against the
team's own expected outcomes; they test robustness, not accuracy on unseen claims.

**Why human review.** The system routes to a person whenever it cannot establish a
conclusion from verified evidence: a missing, unreadable, low-quality or unextractable
piece; an invalid field or unknown policy; a peril without a contract clause; no repair
estimate; damage not documented by the estimate; key evidence below 0.7 confidence; an
estimate read by OCR; a disagreement between the rules and the local model; and any
strong fraud indicator (fraud review). **What it cannot establish:** the content of
photos (no damage recognition), whether a document is genuine, the same estimate reused
across claims, and anything outside the supplied contract's clauses.

# 12. Processing time, estimated cost and limitations

## 12.1 Processing time and resources

| Measurement | Value | Source |
| --- | --- | --- |
| Deterministic pipeline per claim (AI and OCR off; no model or OCR time included) | mean 2.553 ms, median 2.26 ms, p95 2.63 ms, max 11.753 ms (20 runs = 5 × 4 cases) | `results/runtime-report.json` |
| Optional local LLM, cold first call | 96.4 s | `docs/AI_EVALUATION.md` |
| Optional local LLM, warm calls | median 41.9 s (32.1–53.3 s), 31 calls; 1 of 31 above the 90 s production timeout | same |
| Optional local LLM, time per document | fallback 16.5 s on average (13 of 34 documents called the model); crosscheck 41.1 s | same |
| Optional Tesseract OCR | median 1.1 s per page, max 9.05 s (13 scans) | same |
| Model memory | 3.1 GB resident (`ollama ps`); 3.3 GB on disk | same, `MIATECH.md` |

The optional LLM and OCR times are added to the pipeline time only when those aids are
switched on, and only for the documents that need them. Hardware for all measurements: one laptop, AMD Ryzen 5 PRO 5650U, 16 GB RAM, CPU only.
Times vary between runs and machines.

## 12.2 Estimated cost

No paid external API or cloud service is used: the pipeline, the optional language
model and OCR all run locally, so the **external service cost per claim is 0 EUR**.
This does not include hardware, electricity or hosting, which were not measured.

## 12.3 Limitations

1. Photo content is **not analysed**; no damage recognition model is included.
2. The official cases were visible during development: there is **no held-out test of
   decisions**. The AI evaluation set is separate but **small, synthetic and written by
   the team**.
3. CLM-SYN-004 fraud risk differs from the expected label (unknown vs low).
4. Fraud weights, bands and photo thresholds are **hand-set**, not measured on a benchmark.
5. Estimate relevance uses a small vocabulary of parts; unknown parts block automatic
   approval.
6. Clause roles come from title keywords; no free-text retrieval.
7. Theft and glass claims always go to review (no contract clause for them).
8. Cross-claim reuse of the same estimate is not checked.
9. OCR is optional; the **French Tesseract pack is missing** in the tested environment;
   no denoising, so noisy scans fail (detected, no value taken).
10. Confidence values are policy levels, **not calibrated probabilities**.
11. The interface is a local viewer: no login, no editing, and no record of a handler's
    confirmation of an AI or OCR value.
12. The local LLM is slow on CPU (about 40–100 s per estimate), reads repair estimates
    only, and produced one wrong value on the evaluation set (T15).
13. The regex/LLM disagreement flag was not triggered by the real model on the set.
14. A disagreement turns a fraud review into a human review (rule R1 runs before R5);
    the fraud score is kept and shown.
15. No draft decision letter is generated.

# 13. Challenges and future improvements

**Challenges encountered**

- *Honest fraud bands.* CLM-SYN-004 forced a choice between matching the expected label
  and reporting what was actually checked; the team chose the honest *unknown* and
  documented the deviation.
- *Vision.* Two local vision-language models (llava:7b, qwen3.5:4b) inverted damage
  presence on simple renders, no damage model with a verified licence was found, and
  CPU-only training was not feasible in time, so no vision model was shipped.
- *Making an LLM safe to use.* A model can be fooled by injected text or pick the wrong
  line. The answer was a verifier that re-reads every value from a verbatim quote,
  confidence caps below the decision thresholds and human review; T15 shows that the
  verifier cannot catch every semantically wrong line.
- *Latency.* The first model call takes longer than the 90 s default timeout on CPU; the
  pipeline then falls back to the rules, and the demo pre-warms the model.
- *French OCR.* The French language pack was unavailable in the test environment.

**Future improvements**

- A held-out test set of whole claims, with labels fixed before running.
- A licensed damage-detection model (e.g. trained on VehiDE), off by default, capped
  below the decision threshold, human review on any conflict.
- Install the French OCR pack and add image denoising; measure on real scans.
- A stricter verifier for balance/deposit lines; record a handler's confirmation.
- Cross-claim duplicate detection by document hash; a draft decision letter.
- Measure fraud indicators on a labelled dataset before trusting the weights.

# 14. How to reproduce

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # requirements-ui.txt for the interface
python -m pytest -W error                               # test suite
python -m vericlaim process data/synthetic-dataset --claim-id CLM-SYN-001 --explain
python -m vericlaim results                             # regenerate results/
python -m vericlaim evaluate                            # regenerate metrics.json, runtime-report.json
streamlit run app/streamlit_app.py                      # optional interface
# optional local AI aids (off by default; need Ollama with qwen3.5:4b, tesseract, pdftoppm)
python -m vericlaim process evaluation/demo-claims/ai-fallback --llm fallback --llm-timeout 180
python -m vericlaim process evaluation/demo-claims/ocr-scan --ocr
```

# 15. References

- Team documentation: `README.md`, `MIATECH.md`, `docs/AI_EVALUATION.md`,
  `docs/DEMO_SCRIPT.md`, `docs/screenshots/`.
- Evidence: `results/metrics.json`, `results/runtime-report.json`,
  `results/CLM-SYN-001/` … `results/CLM-SYN-004/`, `evaluation/ai-results/ai-eval-results.json`,
  `evaluation/ai-dataset/labels.json`.
- Organisers' material: `BRIEF.md`, `ARCHITECTURE.md`, `SUBMISSION.md`,
  `EVALUATION.md`, `EVALUATOR_GUIDE.md`, `RESULTS_EXPECTATIONS.md`,
  `contracts/evidence-store.schema.json`, `data/synthetic-dataset/`.
- Tools: Ollama (https://ollama.com), model `qwen3.5:4b` from the Ollama library;
  Tesseract OCR (https://github.com/tesseract-ocr/tesseract, Apache 2.0).
- Investigated, not used: VehiDE,
  https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection
  (Hoang et al., *J. Inf. Telecommun.* 2024, doi:10.1080/24751839.2024.2367387).
