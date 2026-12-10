"""Contract agent: each clause of the policy contract -> one citable evidence.

``## Clause C-01 - Collision damage`` starts a clause; its body runs to the next
``##`` heading. Each clause becomes ``ev-contract-c-01`` whose ``source_ref``
gives the exact line range (``auto-policy-synthetic.md#L3-L5``) and whose
``claim`` is the clause text, verbatim.

A malformed contract (a "Clause" heading that does not parse, a duplicate id,
an empty clause, no clause at all) is reported as data; only well-formed
clauses are returned in ``clause_ids``, so nothing else can ever be cited.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from ..errors import ErrorState
from ..schemas import Evidence, SourceType

_HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
_CLAUSE = re.compile(r"^Clause\s+(C-\d{2,})\s*[-–—:]\s*(.+)$")


@dataclass
class ContractResult:
    evidences: list[Evidence] = field(default_factory=list)
    clause_ids: set[str] = field(default_factory=set)
    problems: list[str] = field(default_factory=list)


def parse(contract_path: Path) -> ContractResult:
    path = Path(contract_path)
    result = ContractResult()
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        result.problems.append(f"contract unreadable: {type(e).__name__}")
        return _with_problem_evidence(result, path)

    sections: list[tuple[str, str, int, list[tuple[int, str]]]] = []   # id, title, heading line, body lines
    current = None
    for no, line in enumerate(lines, start=1):
        h = _HEADING.match(line)
        if h is None:
            if current is not None:
                current[3].append((no, line))
            continue
        current = None
        text = h.group(1)
        if not re.match(r"clause\b", text, re.I):
            continue
        m = _CLAUSE.match(text)
        if m is None:
            result.problems.append(f"line {no}: malformed clause heading {text!r}")
            continue
        current = (m.group(1), m.group(2).strip(), no, [])
        sections.append(current)

    seen: set[str] = set()
    for cid, title, head_no, body in sections:
        if cid in seen:
            result.problems.append(f"duplicate clause id {cid} (line {head_no})")
            continue
        seen.add(cid)
        content = [(n, l) for n, l in body if l.strip()]
        if not content:
            result.problems.append(f"clause {cid} (line {head_no}) is empty")
            continue
        text = " ".join(" ".join(l.split()) for _, l in content)
        first, last = content[0][0], content[-1][0]
        result.clause_ids.add(cid)
        result.evidences.append(Evidence(
            evidence_id=f"ev-contract-{cid.lower()}", source_type=SourceType.CONTRACT,
            source_ref=f"{path.name}#L{first}" if first == last else f"{path.name}#L{first}-L{last}",
            claim=text, confidence=1.0,
            attributes={"clause_id": cid, "title": title, "text": text,
                        "heading_line": head_no, "line_start": first, "line_end": last},
        ))
    if not sections:
        result.problems.append("contract contains no clause")
    return _with_problem_evidence(result, path)


def _with_problem_evidence(result: ContractResult, path: Path) -> ContractResult:
    if result.problems:
        result.evidences.append(Evidence(
            evidence_id="ev-contract-parse-issues", source_type=SourceType.CONTRACT, source_ref=path.name,
            claim=f"Le contrat {path.name} contient des clauses mal formees : " + "; ".join(result.problems) + ".",
            confidence=1.0,
            attributes={"contract_status": "malformed", "problems": result.problems,
                        "error_state": ErrorState.EXTRACTION_FAILED.value},
        ))
    return result
