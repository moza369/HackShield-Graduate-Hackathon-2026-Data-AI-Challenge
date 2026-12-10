"""Optional OCR for PDFs without a usable text layer (Tesseract via subprocess).

* Off by default (``OCRConfig.enabled``). The pypdf text layer stays the primary
  path; OCR runs only when that text is effectively empty.
* Pages are rendered by ``pdftoppm`` and read by ``tesseract`` as subprocesses:
  argument lists (no shell), explicit timeouts, a private temporary folder that
  is always removed, and a page limit.
* Tesseract's TSV output gives word confidences; the page text is rebuilt line
  by line from it, so page and line numbers stay exact.
* Every outcome is a status: ok | low_confidence | empty_output | unavailable |
  no_language | timeout | failed | too_many_pages. Nothing here raises to the caller.
* The text produced is untrusted document content: it is only ever parsed by the
  deterministic extractor, never executed or followed.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

USABLE_MIN_ALNUM = 20          # fewer letters/digits than this = no usable text


def usable_text(text: Optional[str]) -> bool:
    return bool(text) and sum(c.isalnum() for c in text) >= USABLE_MIN_ALNUM


@dataclass(frozen=True)
class OCRConfig:
    enabled: bool = False
    languages: tuple[str, ...] = ("fra", "eng")   # used when installed; missing ones are reported
    dpi: int = 300
    page_timeout_s: float = 60.0
    max_pages: int = 10
    min_mean_confidence: float = 60.0              # below: status low_confidence


@dataclass
class PageText:
    page: int
    text: str
    mean_confidence: Optional[float]               # Tesseract word confidence, 0-100; None if no word
    words: int


@dataclass
class OCRResult:
    status: str
    pages: list[PageText] = field(default_factory=list)
    engine: str = ""
    languages_used: list[str] = field(default_factory=list)
    languages_missing: list[str] = field(default_factory=list)
    detail: str = ""

    @property
    def text(self) -> str:
        return "\f".join(p.text for p in self.pages)       # form feed = page break, as for pypdf text

    @property
    def mean_confidence(self) -> Optional[float]:
        confs = [p.mean_confidence for p in self.pages if p.mean_confidence is not None]
        return round(sum(confs) / len(confs), 1) if confs else None


Runner = Callable[..., subprocess.CompletedProcess]


class OCREngine:
    def __init__(self, config: OCRConfig, runner: Runner = subprocess.run,
                 which: Callable[[str], Optional[str]] = shutil.which):
        self.config, self._run, self._which = config, runner, which
        self._probe: Optional[tuple[str, list[str], list[str], str]] = None   # status, used, missing, engine

    # -- environment ------------------------------------------------------------------------------
    def probe(self) -> tuple[str, list[str], list[str], str]:
        if self._probe is not None:
            return self._probe
        if not self._which("tesseract"):
            self._probe = ("unavailable", [], list(self.config.languages), "tesseract not installed")
            return self._probe
        if not self._which("pdftoppm"):
            self._probe = ("unavailable", [], list(self.config.languages), "pdftoppm (poppler) not installed")
            return self._probe
        try:
            ver = self._run(["tesseract", "--version"], capture_output=True, text=True, timeout=10)
            langs = self._run(["tesseract", "--list-langs"], capture_output=True, text=True, timeout=10)
        except (subprocess.TimeoutExpired, OSError) as e:
            self._probe = ("unavailable", [], list(self.config.languages), f"tesseract probe failed: {type(e).__name__}")
            return self._probe
        engine = ((ver.stdout or ver.stderr or "").splitlines() or ["tesseract"])[0].strip()
        installed = {l.strip() for l in (langs.stdout or "").splitlines()[1:] if l.strip()}
        used = [l for l in self.config.languages if l in installed]
        missing = [l for l in self.config.languages if l not in installed]
        self._probe = ("ok" if used else "no_language", used, missing, engine)
        return self._probe

    # -- OCR ------------------------------------------------------------------------------------------
    def ocr_pdf(self, pdf: Path, page_count: Optional[int]) -> OCRResult:
        status, used, missing, engine = self.probe()
        if status != "ok":
            return OCRResult(status, engine=engine if status == "no_language" else "", languages_missing=missing,
                             detail=engine if status == "unavailable" else
                             f"none of the languages {list(self.config.languages)} is installed")
        n = page_count or 0
        if n < 1:
            return OCRResult("failed", engine=engine, languages_used=used, languages_missing=missing,
                             detail="page count unknown")
        if n > self.config.max_pages:
            return OCRResult("too_many_pages", engine=engine, languages_used=used, languages_missing=missing,
                             detail=f"{n} pages > limit {self.config.max_pages}")
        pages: list[PageText] = []
        with tempfile.TemporaryDirectory(prefix="vericlaim-ocr-") as tmp:
            for p in range(1, n + 1):
                prefix = Path(tmp) / f"p{p}"
                try:
                    r = self._run(["pdftoppm", "-r", str(self.config.dpi), "-f", str(p), "-l", str(p),
                                   "-png", "-singlefile", str(pdf), str(prefix)],
                                  capture_output=True, text=True, timeout=self.config.page_timeout_s)
                    if r.returncode != 0 or not prefix.with_suffix(".png").is_file():
                        return OCRResult("failed", engine=engine, languages_used=used, languages_missing=missing,
                                         detail=f"page {p} could not be rendered")
                    r = self._run(["tesseract", str(prefix.with_suffix(".png")), "stdout", "-l", "+".join(used), "tsv"],
                                  capture_output=True, text=True, timeout=self.config.page_timeout_s)
                except subprocess.TimeoutExpired:
                    return OCRResult("timeout", engine=engine, languages_used=used, languages_missing=missing,
                                     detail=f"page {p} took longer than {self.config.page_timeout_s:g} s")
                except OSError as e:
                    return OCRResult("failed", engine=engine, languages_used=used, languages_missing=missing,
                                     detail=f"page {p}: {type(e).__name__}")
                if r.returncode != 0:
                    return OCRResult("failed", engine=engine, languages_used=used, languages_missing=missing,
                                     detail=f"tesseract exited with {r.returncode} on page {p}")
                page = parse_tsv(r.stdout or "", p)
                if page is None:
                    return OCRResult("failed", engine=engine, languages_used=used, languages_missing=missing,
                                     detail=f"malformed tesseract output on page {p}")
                pages.append(page)
        result = OCRResult("ok", pages=pages, engine=engine, languages_used=used, languages_missing=missing)
        if not usable_text(result.text):
            result.status, result.detail = "empty_output", "OCR produced no usable text"
        elif (result.mean_confidence or 0) < self.config.min_mean_confidence:
            result.status = "low_confidence"
            result.detail = f"mean word confidence {result.mean_confidence} < {self.config.min_mean_confidence:g}"
        return result


TSV_HEADER = ["level", "page_num", "block_num", "par_num", "line_num", "word_num",
              "left", "top", "width", "height", "conf", "text"]


def parse_tsv(tsv: str, page: int) -> Optional[PageText]:
    """Rebuild page text (one line per Tesseract line) and the mean word confidence.
    Returns None when the output is not Tesseract TSV."""
    rows = tsv.splitlines()
    if not rows or rows[0].split("\t") != TSV_HEADER:
        return None
    lines: dict[tuple[int, int, int], list[str]] = {}
    confs: list[float] = []
    for row in rows[1:]:
        cols = row.split("\t")
        if len(cols) != len(TSV_HEADER):
            if len(cols) == len(TSV_HEADER) - 1:      # level-5 row whose text is empty
                continue
            return None
        if cols[0] != "5":
            continue
        word = cols[11].strip()
        try:
            conf = float(cols[10])
            key = (int(cols[2]), int(cols[3]), int(cols[4]))
        except ValueError:
            return None
        if not word:
            continue
        lines.setdefault(key, []).append(word)
        if conf >= 0:
            confs.append(conf)
    text = "\n".join(" ".join(words) for _, words in sorted(lines.items()))
    return PageText(page=page, text=text, mean_confidence=round(sum(confs) / len(confs), 1) if confs else None,
                    words=len(confs))
