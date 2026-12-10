# VeriClaim demo script (6 minutes)

Follows the demonstration format of `SUBMISSION.md`: incoming claim → specialists'
outputs → EvidenceStore → decision, citations and fraud score → degraded case.
It then adds the optional AI/OCR aids, measured results and limits. Every value
quoted below is what the pipeline produces on the kit data; say nothing that
is not on screen or in `results/`.

| Time | Section | Where |
| --- | --- | --- |
| 0:00 | 1. The incoming claim | terminal |
| 0:40 | 2. Specialists' outputs | UI, CLM-SYN-001 |
| 1:30 | 3. The EvidenceStore | UI tab *Evidence* + `results/` |
| 2:10 | 4. Decision, citations, fraud score | UI, CLM-SYN-001 then CLM-SYN-003 |
| 3:10 | 5. Degraded case | UI + terminal, CLM-SYN-002 |
| 4:00 | 6. Optional AI and OCR, and their boundary | UI, two demo claims processed beforehand |
| 5:15 | 7. Measured results and limits | terminal |
| 6:00 | end | |

## Before the session (15 minutes ahead)

```bash
pip install -r requirements-ui.txt                  # once
python -m pytest                                    # expect no failure (Tesseract/Streamlit tests skip if absent)
ollama ps                                           # optional: is Ollama running?
# Optional: warm the local model (first call ~95-100 s, later calls ~40 s)
python -m vericlaim process evaluation/demo-claims/ai-fallback --llm fallback --llm-timeout 180
VERICLAIM_LLM_TIMEOUT=180 streamlit run app/streamlit_app.py      # http://localhost:8501
```

Windows PowerShell: `$env:VERICLAIM_LLM_TIMEOUT=180; streamlit run app/streamlit_app.py`.

**Prepare the AI and OCR claims in the browser, so no model call happens during the talk:**

1. Open `http://localhost:8501/?page=new`.
2. *Processing options*: model **Fallback: only when the rules miss a field**, OCR unticked.
   Tab **Local claim folder** → path `evaluation/demo-claims/ai-fallback` → **Process folder**.
   Wait for the success message (~40 s with a warm model).
3. *Processing options*: model **Off (deterministic only)**, tick **OCR for PDFs without a text
   layer (Tesseract)**. Path `evaluation/demo-claims/ocr-scan` → **Process folder** (~2 s).
4. Click **Claims** in the top bar: the list now shows the five kit claims plus
   `EVAL-DEMO-AI-T02` and `EVAL-DEMO-OCR-S02`. **Keep this browser tab.** Claims processed in
   the UI live in this session only; typing a new URL starts a new session and loses them.

If Ollama is unavailable, skip step 2 and use `docs/screenshots/10-extraction-ai-llm.png` in
section 6. If Tesseract is unavailable, use `docs/screenshots/11-extraction-ai-ocr.png`.

Keep a terminal open at the repository root, with a large font.

---

## 0:00 — 1. The incoming claim (40 s)

Terminal:

```bash
python -c "import json; print(json.dumps(json.load(open('data/synthetic-dataset/claims.json'))[0], indent=2))"
cat data/sample-claim/repair-estimate.txt; echo
```

Say:
- "A policyholder declares a **collision on 17 November 2026**, policy `POL-SYN-AUTO-001`,
  **1 850 EUR** declared, with two attachments: a photo of the left side and a repair estimate."
- "The estimate says *Montant total TTC: 1850 EUR*. Our job: turn this file into a decision a
  handler can verify, or into a clear reason why a person must look at it."

*Transition:* "Let's give this file to VeriClaim."

## 0:40 — 2. Specialists' outputs (50 s)

Browser: **Claims** → row **CLM-SYN-001** → **Open**.

- Point at **Processing workflow**: six stages, all *Completed* (Claim received, Document
  extraction, Evidence validation, Policy assessment, Fraud assessment, Final decision).
- "Five specialists work on the file: the form, the estimate, the photo, the policy and the
  contract. Each writes evidence; none of them decides."
- Tab **Extraction & AI** → table of extracted values: each value with its extractor, the exact
  file and line (the total at `repair-estimate.txt#L5`), confidence and status.
  "Local model: off. OCR: not needed. Everything here was read by deterministic rules."
- Tab **Photos**: "Photos are checked for format, size and basic quality only. No
  damage-recognition model is used, so a photo never counts as proof of damage."

*Transition:* "All of this lands in one place: the EvidenceStore."

## 1:30 — 3. The EvidenceStore (40 s)

Tab **Evidence** → switch on **Show only evidence cited by the decision** → open
`ev-pdf-repair-estimate-amount`.

- On screen: source *Document*, reference `repair-estimate.txt#L5`, confidence 0.95, and the
  statement quoting "Montant total TTC: 1850 EUR".
- "17 pieces of evidence for this claim, each with an id, a source reference and a confidence.
  The store is validated against the kit's contract `contracts/evidence-store.schema.json`; the
  file is `results/CLM-SYN-001/evidence-store.json`."
- "The arbiter decides from this store alone. It never opens the raw files: a test deletes the
  files after extraction and checks that the decision is identical."

*Transition:* "So what does the arbiter decide, and can we check it?"

## 2:10 — 4. Decision, citations and fraud score (60 s)

Scroll up on CLM-SYN-001.

- Decision card: **Covered**, eligible amount **1 550 EUR**, risk **Low**, chip **Citations verified**.
- **Why** panel → open *Eligible amount = estimate total - deductible*: it shows
  `ev-pdf-repair-estimate-amount` (1850 EUR, line 5) and `ev-policy-deductible` (300 EUR) with
  clause **C-05**. "Every conclusion cites evidence ids and clauses. The citation gate checks
  that each id **exists** and that it **supports** the conclusion, for example by recomputing
  1850 − 300. An invented or unsupporting citation is rejected."

**All claims** → **CLM-SYN-003** → **Open**.

- Decision card: **Undetermined**, route **Fraud review**, risk **High**.
- Tab **Consistency & fraud**: score **0.80**; two suspicious indicators: declared 9 800 EUR vs
  estimate 1 850 EUR, and an estimate dated 18 November, **before** the 25 November incident.
- "Two corroborating indicators give a high risk. That is a reason for an investigator to look,
  **never an accusation**: the claim is routed to fraud review with clause C-04, not refused."

*Transition:* "Now, what happens when the file is incomplete?"

## 3:10 — 5. Degraded case: a missing document (50 s)

**All claims** → **CLM-SYN-002** → **Open**.

- Decision card: **Undetermined**, **Human review**, risk **Unknown**.
- **Why** (the explanation is generated in French): *"Aucun devis de reparation exploitable dans le
  dossier : le montant ne peut pas etre etabli. [...] Une piece manquante ne prouve pas une fraude
  (C-03)."* Say: "No usable estimate, so no amount; a missing piece is not proof of fraud."
- Tab **Review & audit trail**: *Why a person must review this claim* → "No repair estimate in
  the file".
- "The risk is *unknown*, not *low*: two fraud checks could not run without an estimate, so the
  system refuses to call the claim safe."

Terminal (same result from the CLI; exit code 10 means "needs review"):

```bash
python -m vericlaim process data/synthetic-dataset --claim-id CLM-SYN-002; echo "exit code $?"
```

- "It does not invent an amount, and it explains why it stops. We tested 15 such perturbations:
  deleted estimate, truncated photo, binary junk, impossible date, two totals... each ends in a
  documented review state."

*Transition:* "Sometimes the rules cannot read an estimate at all. That is where the optional AI
aids come in, and where their limits matter most."

## 4:00 — 6. Optional AI and OCR, and their boundary (75 s)

Both claims were processed before the session (see preparation): no waiting on a model.

**Claims** → **EVAL-DEMO-AI-T02** → **Open** → tab **Extraction & AI**.

- "This estimate says *Reste à payer* instead of a total label, so the rules miss the total.
  In *fallback* mode only, a local model, qwen3.5:4b running on this laptop through Ollama, is
  asked. Nothing leaves the machine, and AI is **off by default**."
- Language-model card: *Completed*, 6 fields proposed, 6 verified.
- Table: total **940 EUR** from *Local LLM (verified)*, reference `estimate-T02.txt#L10`,
  confidence **0.60**. "The model must quote a line of the document word for word, and the
  value is re-read from that quote by our own parsers; otherwise it is rejected."
- Decision card: still **Human review**. "0.60 is below the 0.70 every decision rule needs. The
  model helps the handler; it cannot approve a claim."

**All claims** → **EVAL-DEMO-OCR-S02** → **Open** → tab **Extraction & AI**.

- OCR card: *Read*, Tesseract, language **eng**, missing **fra**, mean confidence **89.4**,
  human review required. "The French pack is not installed here, and the screen says so."
- Table: total **1296** at `estimate-S02.pdf#page=1&L=6`, from *Tesseract OCR*, confidence 0.65.
  Decision: **Human review**, reason *Estimate read by OCR*.
- Point at the blue box: "**AI and OCR only propose candidate evidence. The rules decide, the
  citation gate checks, and a person confirms.**"

*Transition:* "How well does all this work? Here is what we measured, and what we did not."

## 5:15 — 7. Measured results and limits (45 s)

Terminal:

```bash
python -m vericlaim evaluate --out /tmp/vc-eval | head -4
```

On screen: decision 4/4, route 4/4, fraud risk 3/4, citations 22/22, 0 schema errors,
15/15 perturbations; latency a few milliseconds per claim; cost 0 EUR.

Say:
- "The fraud-risk miss is CLM-SYN-004: we report *unknown* where the kit expects *low*, because
  the attached estimate concerns another event, so the damage checks cannot run. We kept the
  honest answer and documented the deviation."
- "On 34 synthetic estimates we wrote ourselves (84 field values), the local model raised
  recall from 94.7% to 97.4% but added **one wrong value**, a balance-due line; precision went
  from 100% to 98.7%. 13 safety cases, including prompt injection, never produced an approval.
  Details: `docs/AI_EVALUATION.md`."
- Limits, plainly: synthetic data only; the four official cases were seen during development;
  the AI set is small and ours; no photo content analysis or damage detection; the local model
  takes 40-100 s per estimate on CPU.

Close (15 s): "VeriClaim decides with rules a handler can audit, cites every piece of evidence,
and sends doubt to people. AI helps read documents; it never decides."

---

## If something goes wrong

| Problem | Do this |
| --- | --- |
| Model not ready / Ollama down | Section 6: show `docs/screenshots/10-extraction-ai-llm.png` (real qwen3.5:4b fallback run on the same T02 estimate, attached to CLM-SYN-001 there) |
| Tesseract missing | Show `docs/screenshots/11-extraction-ai-ocr.png` |
| Session claims lost (page reloaded) | Use the screenshots above; do **not** re-run the model live |
| UI does not start | Run sections 1-5 and 7 from the terminal: `python -m vericlaim process data/synthetic-dataset --claim-id CLM-SYN-00X --explain` for X = 1, 3, 2, and show `results/` |
| Running long | Cut the CLI command in section 5 and the OCR half of section 6 |

## Likely questions (answers in `MIATECH.md` § Answers to the defense questions)

- *Deterministic vs probabilistic?* The decision path is deterministic. The optional model and
  OCR only add evidence below the decision thresholds.
- *How do you stop the arbiter using a raw document?* It receives a blind view of the store; a
  test runs it with the raw files deleted; another checks its modules cannot reach the raw pieces.
- *How do you detect an invented citation?* An existence check against the store and contract,
  then a support check per conclusion; a failure rejects the decision.
- *What must go to a human?* Missing or unreadable pieces, ambiguity, low-confidence key
  evidence, AI/rules disagreement, OCR-read estimates; fraud indicators go to fraud review.
- *What did you not measure?* Real-world accuracy, photo content, real claims, French OCR.
