"""Independent evaluation of the AI layer (LLM estimate extraction, OCR).

Kept apart from the official development cases in ``data/``: the documents are
synthetic, written by the MIATECH team for this evaluation, and every expected
value is tied to the exact page and line where it is printed.

    python -m vericlaim.ai_eval build     # (re)generate evaluation/ai-dataset/
    python -m vericlaim.ai_eval run       # run all methods, write evaluation/ai-results/
"""
