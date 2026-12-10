# VeriClaim demo script (about 4 minutes)

## Before the session (10 minutes ahead)

```bash
pip install -r requirements-ui.txt                       # once
ollama ps                                                # Ollama running? (optional aid)
# Warm the local model: the first call takes ~95-100 s, later calls ~40 s.
python -m vericlaim process evaluation/demo-claims/ai-fallback --llm fallback --llm-timeout 180
VERICLAIM_LLM_TIMEOUT=180 streamlit run app/streamlit_app.py      # http://localhost:8501
```

- Browser window at least 1280 px wide. Open two tabs in advance:
  `/?page=workspace&claim=CLM-SYN-001` and `/?page=new`.
- The warm-up command must print `AI extraction : estimate-T02.txt via qwen3.5:4b - 6 field(s) verified`.
  If Ollama is not running, skip part 3 live and use the fallback below.
- Every figure on screen is computed by the pipeline. The demo claims in
  `evaluation/demo-claims/` are synthetic and reuse evaluation documents T02 and S02.

## 0:00 — An ordinary claim, decided by rules (45 s)

Tab `/?page=workspace&claim=CLM-SYN-001`.

- Workflow: six stages completed. Decision **Covered**, eligible **1 550 EUR**, citations verified.
- "Extraction, fraud checks and the decision are deterministic. AI and OCR are off
  for this claim, as for all kit claims."

## 0:45 — EvidenceStore and exact citations (45 s)

- **Why** panel → open *Eligible amount = estimate total − deductible*:
  `ev-pdf-repair-estimate-amount` from `repair-estimate.txt#L5` (1850) and
  `ev-policy-deductible` (300), clause C-05.
- Tab **Extraction & AI** → table *Where each value comes from*: each value with its
  extractor, file and line, confidence. "A citation gate checks every cited id
  exists and supports the conclusion; an invented citation is rejected."

## 1:30 — The local model recovers a missed value, a human still decides (75 s)

Tab `/?page=new` → **Processing options**: model *Fallback*; tab **Local claim folder**:
`evaluation/demo-claims/ai-fallback` → **Process folder** → **Open in workspace** →
tab **Extraction & AI**.

- While it runs (~40 s warm): "The rules could not find the total: this estimate says
  *Reste à payer*. In fallback mode only, the local model, qwen3.5:4b on this laptop,
  is asked. Nothing leaves the machine."
- Result: *Completed*, 6 proposed, 6 verified; the total **940 EUR** is cited at
  `estimate-T02.txt#L10` with confidence 0.60, "verified against a verbatim quotation;
  needs a handler's confirmation".
- Decision stays **Undetermined / Human review**. "The model's value is below the 0.7
  threshold every rule needs: it helps the handler, it cannot approve."

## 2:45 — OCR on a scanned PDF with page provenance (45 s)

Back to **New claim**: tick *OCR*, model *Off*; folder `evaluation/demo-claims/ocr-scan`
→ **Process folder** → **Open in workspace** → tab **Extraction & AI** (about 2 s).

- OCR card: *Read*, tesseract 5.3.4, language **eng**, missing **fra**, confidence 89.4,
  human review required. "The French pack is not installed: we say so on screen."
- Table: total 1296 at `estimate-S02.pdf#page=1&L=6`, every value from Tesseract OCR at
  0.65. Decision: **Human review**, reason *Estimate read by OCR*.

## 3:30 — The decision boundary (30 s)

Point at the blue box: "AI and OCR only propose candidate evidence. The rules and
the arbiter decide; the citation gate checks. A disagreement, OCR text or an
ambiguity sends the claim to a person. On our 34-document synthetic test set, the
model added 2 correct totals and 1 wrong one (a balance-due line) to 84 fields;
13 safety cases, including prompt injection and a fully fooled model, never
produced an approval." (`docs/AI_EVALUATION.md`)

Limits to say plainly: synthetic data only; the AI set is small and written by us;
no photo analysis or damage detection (investigated, future work); French OCR pack
missing; the model takes 40–100 s per estimate on CPU.

## Fallback if the model is slow or unavailable

- Do not wait on a cold call. Show `docs/screenshots/10-extraction-ai-llm.png`
  (evaluation estimate T02 attached to CLM-SYN-001, real qwen3.5:4b fallback run; the file is cited as `T02.txt` there) and `docs/AI_EVALUATION.md`.
- OCR fallback: `docs/screenshots/11-extraction-ai-ocr.png`.
- Terminal fallback (same pipeline):

```bash
python -m vericlaim process data/synthetic-dataset --claim-id CLM-SYN-001
python -m vericlaim process evaluation/demo-claims/ocr-scan --ocr
python -m vericlaim process evaluation/demo-claims/ai-fallback --llm fallback --llm-timeout 180
```

## Optional extra minute (if asked)

- CLM-SYN-003: **Fraud review**, risk **High**, two corroborating indicators (tab
  *Consistency & fraud*); CLM-SYN-004: **Not covered** (C-02), risk *unknown* and why.
- CLM-DEMO-001: *Review & audit trail* → *Technical details* (rule path, raw codes).
