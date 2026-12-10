"""VeriClaim demo interface (MIATECH).

    pip install -r requirements-ui.txt
    streamlit run app/streamlit_app.py

Pages: Dashboard · Claims · Claim workspace · New claim. URL parameters
``?page=workspace&claim=CLM-SYN-003`` open a claim directly (``?claim=`` alone
also works); ``&tab=ai`` opens the "Extraction & AI" tab.

Presentation only. Every value comes from ``vericlaim.view``, which reads the real
pipeline output; this file holds layout and navigation, no decision logic. Every
value inserted into HTML is escaped.
"""

from __future__ import annotations

import html
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                      # run from a checkout without installing the package
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from vericlaim import view  # noqa: E402
from vericlaim.cli import resolve_source  # noqa: E402

WORKSPACE_TABS = {"evidence": "Evidence", "ai": "Extraction & AI", "clauses": "Policy clauses",
                  "fraud": "Consistency & fraud", "photos": "Photos", "review": "Review & audit trail"}
PAGES = {"dashboard": "Dashboard", "claims": "Claims", "workspace": "Workspace", "new": "New claim"}
NAV_ICONS = {"dashboard": ":material/space_dashboard:", "claims": ":material/list_alt:",
             "workspace": ":material/description:", "new": ":material/add_circle:"}

# status -> (text, background, border)
STATUS_COLORS = {
    "covered": ("#047857", "#ECFDF5", "#A7F3D0"),
    "not_covered": ("#B91C1C", "#FEF2F2", "#FECACA"),
    "human_review": ("#B45309", "#FFFBEB", "#FDE68A"),
    "fraud_review": ("#86198F", "#FDF4FF", "#F5D0FE"),
    "rejected": ("#9A3412", "#FFF7ED", "#FED7AA"),
    "error": ("#374151", "#F3F4F6", "#D1D5DB"),
}
RISK_COLORS = {"low": "#047857", "medium": "#B45309", "high": "#B91C1C", "unknown": "#4B5563"}
STAGE_STYLE = {"completed": ("#047857", "#ECFDF5", "✓"), "issues": ("#B45309", "#FFFBEB", "!"),
               "skipped": ("#6B7280", "#F3F4F6", "–"), "failed": ("#B91C1C", "#FEF2F2", "✕")}
STAGE_TEXT = {"completed": "Completed", "issues": "Completed with issues", "skipped": "Skipped", "failed": "Failed"}

CSS = """
<style>
  :root { --navy:#0B1F3A; --blue:#2563EB; --ink:#111827; --muted:#6B7280; --line:#E6E8EC; --soft:#F7F8FA; }
  html, body, [class*="css"] { font-family: Inter, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", sans-serif; }
  .stApp { background:#FFFFFF; }
  [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display:none; }
  .block-container { padding-top:2.6rem; padding-bottom:2rem; max-width:1240px; }
  h1,h2,h3,h4 { color:var(--navy); letter-spacing:-0.01em; }
  .vc-top { display:flex; align-items:center; gap:12px; padding:2px 0 0 0; }
  .vc-logo { width:34px; height:34px; border-radius:8px; background:var(--navy); color:#fff; display:flex;
             align-items:center; justify-content:center; font-weight:700; font-size:15px; }
  .vc-name { font-weight:700; font-size:1.15rem; color:var(--navy); line-height:1.1; }
  .vc-sub { color:var(--muted); font-size:.78rem; }
  .vc-rule { border:0; border-top:1px solid var(--line); margin:10px 0 22px 0; }
  .vc-h1 { font-size:1.55rem; font-weight:700; color:var(--navy); margin:0 0 2px 0; }
  .vc-lead { color:var(--muted); margin:0 0 18px 0; font-size:.95rem; }
  .vc-kpi { border:1px solid var(--line); border-radius:12px; padding:14px 16px; background:#fff; }
  .vc-kpi .k { color:var(--muted); font-size:.78rem; font-weight:500; }
  .vc-kpi .v { color:var(--ink); font-size:1.45rem; font-weight:650; margin-top:2px; }
  .vc-kpi .d { color:var(--muted); font-size:.75rem; margin-top:2px; }
  .vc-prov { width:100%; border-collapse:collapse; font-size:.82rem; }
  .vc-prov th { text-align:left; color:var(--muted); font-weight:600; border-bottom:1px solid var(--line); padding:6px; }
  .vc-prov td { border-bottom:1px solid var(--line); padding:6px; vertical-align:top; }
  .vc-chip { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.76rem; font-weight:600;
             border:1px solid; white-space:nowrap; }
  .vc-id { font-weight:650; color:var(--ink); }
  .vc-meta { color:var(--muted); font-size:.85rem; }
  .vc-dec { border-radius:14px; padding:18px 22px; border:1px solid; }
  .vc-dec .lbl { font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; opacity:.85; font-weight:600; }
  .vc-dec .val { font-size:1.7rem; font-weight:700; line-height:1.15; margin-top:2px; }
  .vc-dec .amt { font-size:1rem; margin-top:6px; }
  .vc-steps { display:flex; gap:0; margin:6px 0 4px 0; }
  .vc-step { flex:1; position:relative; text-align:center; padding:0 6px; }
  .vc-step:not(:last-child)::after { content:""; position:absolute; top:15px; left:calc(50% + 18px);
             right:calc(-50% + 18px); border-top:2px solid var(--line); }
  .vc-dot { width:30px; height:30px; border-radius:50%; margin:0 auto 6px auto; display:flex; align-items:center;
            justify-content:center; font-weight:700; font-size:.9rem; border:1px solid; }
  .vc-step .t { font-size:.8rem; font-weight:600; color:var(--ink); }
  .vc-step .s { font-size:.72rem; color:var(--muted); }
  .vc-sig { border:1px solid var(--line); border-left:4px solid; border-radius:8px; padding:10px 12px; margin:8px 0;
            background:#fff; }
  .vc-sig .n { font-weight:600; color:var(--ink); }
  .vc-sig .x { font-size:.88rem; color:#374151; margin-top:2px; }
  .vc-sig .e { font-size:.78rem; color:var(--muted); margin-top:4px; }
  .vc-clause { border:1px solid var(--line); border-radius:10px; padding:12px 14px; margin:8px 0; background:#fff; }
  .vc-clause.cited { border-color:#BFDBFE; background:#F8FAFF; }
  .vc-muted { color:var(--muted); font-size:.86rem; }
  .vc-empty { border:1px dashed #D1D5DB; border-radius:14px; padding:34px; text-align:center; color:var(--muted); }
  .vc-empty b { color:var(--ink); display:block; font-size:1.05rem; margin-bottom:4px; }
  code { color:var(--navy); background:#F1F5F9; padding:1px 5px; border-radius:4px; font-size:.82em; }
  div[data-testid="stExpander"] details { border-radius:10px; border-color:var(--line); }
  .stTabs [data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid var(--line); }
  .stTabs [data-baseweb="tab"] { padding:8px 14px; }
</style>
"""


# --------------------------------------------------------------------------- helpers

def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def eur(value) -> str:
    return "—" if value is None else f"{value:,.0f} EUR".replace(",", " ")


def chip(text: str, fg: str, bg: str, border: str | None = None) -> str:
    return (f'<span class="vc-chip" style="color:{fg};background:{bg};border-color:{border or bg}">'
            f"{esc(text)}</span>")


def status_chip(status: str) -> str:
    fg, bg, border = STATUS_COLORS[status]
    return chip(view.STATUS_STYLES[status][0], fg, bg, border)


def risk_chip(risk: str, label: str) -> str:
    return chip(f"Fraud risk · {label}", RISK_COLORS[risk], "#FFFFFF", "#E5E7EB")


def md(text: str) -> None:
    st.markdown(text, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def processed(path: str, claim_param: str | None, policies: str | None = None, contract: str | None = None) -> dict:
    kwargs = {}
    if policies:
        kwargs["policies_path"] = Path(policies)
    if contract:
        kwargs["contract_path"] = Path(contract)
    return view.run(path, claim_param, **kwargs)


# --------------------------------------------------------------------------- state & navigation

def registry() -> dict[str, dict]:
    """key -> {key, source, origin, view}: the five kit claims, then claims processed in this session."""
    entries = {}
    for c in view.demo_claims():
        entries[c["claim_id"]] = {"key": c["claim_id"], "source": c["source"], "origin": "kit",
                                  "view": processed(str(c["path"]), c["claim_param"])}
    for e in st.session_state.get("extra", []):
        entries[e["key"]] = e
    return entries


def go(page: str, claim: str | None = None) -> None:
    st.session_state["page"] = page
    if claim is not None:
        st.session_state["claim"] = claim


def sync_from_url() -> None:
    if st.session_state.get("_url_read"):
        return
    st.session_state["_url_read"] = True
    page, claim = st.query_params.get("page"), st.query_params.get("claim")
    if claim:
        st.session_state["claim"] = claim
        st.session_state["page"] = "workspace"
    if page in PAGES:
        st.session_state["page"] = page
    if st.query_params.get("tab") in WORKSPACE_TABS:
        st.session_state["open_tab"] = WORKSPACE_TABS[st.query_params["tab"]]


def sync_to_url() -> None:
    st.query_params["page"] = st.session_state["page"]
    if st.session_state["page"] == "workspace" and st.session_state.get("claim"):
        st.query_params["claim"] = st.session_state["claim"]
    elif "claim" in st.query_params:
        del st.query_params["claim"]


def top_bar() -> None:
    brand, nav = st.columns([5, 7], vertical_alignment="center")
    with brand:
        md('<div class="vc-top"><div class="vc-logo">VC</div><div><div class="vc-name">VeriClaim</div>'
           '<div class="vc-sub">by MIATECH · traceable claim triage</div></div></div>')
    with nav:
        cols = st.columns(len(PAGES))
        for col, (key, label) in zip(cols, PAGES.items()):
            col.button(label, key=f"nav_{key}", icon=NAV_ICONS[key], width="stretch",
                       type="primary" if st.session_state["page"] == key else "tertiary",
                       on_click=go, args=(key,))
    md('<hr class="vc-rule">')


def page_title(title: str, lead: str) -> None:
    md(f'<div class="vc-h1">{esc(title)}</div><div class="vc-lead">{esc(lead)}</div>')


def empty_state(title: str, text: str) -> None:
    md(f'<div class="vc-empty"><b>{esc(title)}</b>{esc(text)}</div>')


# --------------------------------------------------------------------------- dashboard

def kpi(col, label: str, value, detail: str = "") -> None:
    col.markdown(f'<div class="vc-kpi"><div class="k">{esc(label)}</div><div class="v">{esc(value)}</div>'
                 f'<div class="d">{esc(detail)}</div></div>', unsafe_allow_html=True)


def claim_rows(entries: list[dict], prefix: str, compact: bool = False) -> None:
    for e in entries:
        row = view.summary_row(e["view"], e["source"])
        widths = [2.3, 1.9, 1.3, 1.8, 1.0] if compact else [2.2, 2, 1.4, 1.8, 1.1]
        c1, c2, c3, c4, c5 = st.columns(widths, vertical_alignment="center")
        c1.markdown(f'<div class="vc-id">{esc(e["key"] if e["origin"] != "kit" else row["claim_id"])}</div>'
                    f'<div class="vc-meta">{esc(e["source"])}</div>', unsafe_allow_html=True)
        c2.markdown(f'<div>{esc(row["incident"])}</div><div class="vc-meta">{esc(row["route"])}</div>',
                    unsafe_allow_html=True)
        c3.markdown(f'<div>{esc(eur(row["amount"]))}</div><div class="vc-meta">declared</div>', unsafe_allow_html=True)
        c4.markdown(status_chip(row["status"]) + f'<div class="vc-meta" style="margin-top:4px">Fraud risk: '
                    f'{esc(row["risk"])}</div>', unsafe_allow_html=True)
        c5.button("Open", key=f"{prefix}_{e['key']}", icon=None if compact else ":material/arrow_forward:",
                  width="stretch", on_click=go, args=("workspace", e["key"]), help=f"Open {row['claim_id']}")
        md('<hr style="border:0;border-top:1px solid #F1F2F4;margin:6px 0">')


def page_dashboard(reg: dict) -> None:
    page_title("Claims overview", "Every figure below is computed from the pipeline output of the claims processed "
                                  "in this session.")
    entries = list(reg.values())
    statuses = [view.status_of(e["view"]) for e in entries]
    automatic = sum(s in ("covered", "not_covered") for s in statuses)
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Processed claims", len(entries), "4 official kit cases + demo claim"
        + (" + session uploads" if len(entries) > 5 else ""))
    kpi(k2, "Automatic decisions", automatic, f"{sum(s == 'covered' for s in statuses)} covered · "
                                              f"{sum(s == 'not_covered' for s in statuses)} not covered")
    kpi(k3, "Human reviews", sum(s in ("human_review", "rejected", "error") for s in statuses), "routed to a claims handler")
    kpi(k4, "Fraud reviews", sum(s == "fraud_review" for s in statuses), "routed to an investigator")
    st.write("")
    left, right = st.columns([2.3, 1], gap="large")
    with left:
        with st.container(border=True):
            md("<b>Recent claims</b>")
            claim_rows(entries[::-1][:6], "dash", compact=True)
    with right:
        with st.container(border=True):
            md("<b>Quick actions</b>")
            st.button("Process a new claim", key="dash_new", icon=":material/add:", type="primary",
                      width="stretch", on_click=go, args=("new",))
            st.button("Browse all claims", key="dash_all", icon=":material/list_alt:", width="stretch",
                      on_click=go, args=("claims",))
        with st.container(border=True):
            md("<b>Status legend</b>")
            for key in ("covered", "not_covered", "human_review", "fraud_review"):
                md(f'<div style="margin:6px 0">{status_chip(key)} '
                   f'<span class="vc-meta">{esc(view.STATUS_STYLES[key][1])}</span></div>')
        md('<div class="vc-muted" style="margin-top:8px">Decisions are proposals for a claims handler. '
           'Photos are quality-checked but their content is not analysed.</div>')


# --------------------------------------------------------------------------- claims list

def page_claims(reg: dict) -> None:
    page_title("Claims", "Search and filter processed claims, then open one to see its evidence and decision.")
    f1, f2 = st.columns([2, 3])
    query = f1.text_input("Search", placeholder="Claim ID or incident type", key="claims_search",
                          label_visibility="collapsed")
    labels = {view.STATUS_STYLES[k][0]: k for k in ("covered", "not_covered", "human_review", "fraud_review",
                                                    "rejected", "error")}
    chosen = f2.multiselect("Status", list(labels), placeholder="All statuses", key="claims_status",
                            label_visibility="collapsed")
    entries = []
    for e in reg.values():
        row = view.summary_row(e["view"], e["source"])
        text = f"{e['key']} {row['claim_id']} {row['incident']}".lower()
        if query and query.lower() not in text:
            continue
        if chosen and row["status"] not in {labels[c] for c in chosen}:
            continue
        entries.append(e)
    md(f'<div class="vc-meta" style="margin:4px 0 10px 0">{len(entries)} of {len(reg)} claims</div>')
    if not entries:
        empty_state("No claim matches these filters", "Clear the search or the status filter.")
        return
    with st.container(border=True):
        claim_rows(entries, "list")


# --------------------------------------------------------------------------- claim workspace

def stepper(stages: list[dict]) -> None:
    parts = []
    for s in stages:
        fg, bg, sym = STAGE_STYLE[s["status"]]
        parts.append(f'<div class="vc-step" title="{esc(s["detail"])}"><div class="vc-dot" '
                     f'style="color:{fg};background:{bg};border-color:{fg}33">{sym}</div>'
                     f'<div class="t">{esc(s["label"])}</div><div class="s">{esc(STAGE_TEXT[s["status"]])}</div></div>')
    md('<div class="vc-steps">' + "".join(parts) + "</div>")


def evidence_card(ev: dict) -> None:
    values = {k: v for k, v in ev["attributes"].items()
              if k not in ("document", "kind", "detail", "size_bytes", "pages", "line_no", "page", "label_class",
                           "date_format", "visual_analysis", "ai_rejected_candidates", "ocr_pages",
                           "ai_fields_rejected", "ai_fields_verified") and v not in (None, "", [])}
    md(f'<div class="vc-meta">{esc(view.SOURCE_LABELS.get(ev["source_type"], ev["source_type"]))} · '
       f'<code>{esc(ev["source_ref"])}</code> · confidence {ev["confidence"]:.2f}</div>'
       f'<div style="margin:4px 0 6px 0">{esc(ev["statement"])}</div>')
    if values:
        md("".join(f'<div class="vc-meta">{esc(view.humanize(k))}: <b style="color:#111827">{esc(v)}</b></div>'
                   for k, v in values.items()))


def decision_card(v: dict) -> None:
    d, f = v["decision"], v["fraud"]
    fg, bg, border = STATUS_COLORS[v["status"]]
    amount = (f'<div class="amt">Eligible amount <b>{esc(eur(d["eligible_amount_eur"]))}</b></div>'
              if d["eligible_amount_eur"] is not None else "")
    gate = {"passed": chip("Citations verified", "#047857", "#ECFDF5", "#A7F3D0"),
            "rejected": chip("Citation check failed", "#B91C1C", "#FEF2F2", "#FECACA"),
            "not_applicable": chip("Nothing to cite", "#4B5563", "#F3F4F6", "#E5E7EB")}[d["citation_status"]]
    md(f'<div class="vc-dec" style="color:{fg};background:{bg};border-color:{border}">'
       f'<div class="lbl">Decision</div><div class="val">{esc(d["decision_label"])}</div>{amount}'
       f'<div style="margin-top:10px;display:flex;gap:6px;flex-wrap:wrap">{status_chip(v["status"])}'
       f'{risk_chip(f["risk"], f["risk_label"])}{gate}</div></div>')


def at_a_glance(v: dict) -> None:
    """Short readable facts under the decision, all read from the view."""
    d, f, r = v["decision"], v["fraud"], v["review"]
    facts = [("Route", view.STATUS_STYLES[v["status"]][1])]
    if r["reason_labels"]:
        facts.append(("Review reasons", "; ".join(x["label"] for x in r["reason_labels"][:3])))
    facts.append(("Fraud risk", {"low": "Checked, nothing suspicious found.",
                                 "medium": "One suspicious indicator, not corroborated.",
                                 "high": "Several suspicious indicators corroborate each other.",
                                 "unknown": "Some checks could not run, so the risk cannot be called low."}[f["risk"]]))
    facts.append(("Photos", v["photos"]["overall_label"] + "."))
    facts.append(("AI & OCR", ai_glance(v["ai"])))
    facts.append(("Evidence", f"{len(v['evidences'])} findings, {sum(e['cited'] for e in v['evidences'])} cited; "
                              f"{sum(c['cited'] for c in v['clauses'])} contract clause(s) cited."))
    st.write("")
    with st.container(border=True):
        md("<b>At a glance</b>")
        for label, text in facts:
            md(f'<div style="margin:6px 0"><div class="vc-meta">{esc(label)}</div><div>{esc(text)}</div></div>')


def tab_evidence(v: dict) -> None:
    only_cited = st.toggle("Show only evidence cited by the decision", value=False, key="ev_only_cited")
    items = [e for e in v["evidences"] if e["cited"] or not only_cited]
    if not items:
        empty_state("No evidence", "No EvidenceStore was produced for this claim.")
        return
    items.sort(key=lambda e: (not e["cited"], e["problem"] is None))
    for e in items:
        tag = " · cited" if e["cited"] else ""
        warn = " · problem" if e["problem"] else ""
        with st.expander(f"{e['evidence_id']}  ·  {view.SOURCE_LABELS.get(e['source_type'], e['source_type'])}{tag}{warn}"):
            evidence_card(e)
            if e["used_for"]:
                md('<div class="vc-meta" style="margin-top:6px">Used for: ' + esc("; ".join(e["used_for"])) + "</div>")


def tab_clauses(v: dict) -> None:
    if not v["clauses"]:
        empty_state("No clauses", "The contract could not be read for this claim.")
        return
    md('<div class="vc-muted">Clauses parsed from the policy contract. Highlighted clauses are cited by the decision.</div>')
    for c in sorted(v["clauses"], key=lambda c: (not c["cited"], c["clause_id"])):
        used = "".join(f"<li>{esc(u)}</li>" for u in c["used_for"])
        md(f'<div class="vc-clause {"cited" if c["cited"] else ""}"><b>{esc(c["clause_id"])} · {esc(c["title"])}</b> '
           f'{chip("Cited", "#1D4ED8", "#EFF6FF", "#BFDBFE") if c["cited"] else ""}'
           f'<div style="margin-top:6px">{esc(c["text"])}</div>'
           f'<div class="vc-meta" style="margin-top:6px">Source <code>{esc(c["source_ref"])}</code></div>'
           + (f'<div class="vc-meta" style="margin-top:4px">Used for</div><ul style="margin:2px 0 0 0">{used}</ul>' if used else "")
           + "</div>")


def signal_cards(items: list[dict], color: str, empty: str) -> None:
    if not items:
        md(f'<div class="vc-muted">{esc(empty)}</div>')
    for s in items:
        weight = f" · weight {s['weight']:.2f}" if s.get("weight") is not None else ""
        md(f'<div class="vc-sig" style="border-left-color:{color}"><div class="n">'
           f'{esc(view.SIGNAL_LABELS.get(s["name"], view.humanize(s["name"])))}'
           f' <span class="vc-meta">({esc(s["strength"])}{weight})</span></div><div class="x">{esc(s["explanation"])}</div>'
           f'<div class="e">Evidence: {" ".join(f"<code>{esc(i)}</code>" for i in s["evidence_ids"])} · '
           f'code <code>{esc(s["name"])}</code></div></div>')


def tab_fraud(v: dict) -> None:
    f = v["fraud"]
    c1, c2, c3 = st.columns(3)
    kpi(c1, "Fraud score", "—" if f["score"] is None else f"{f['score']:.2f}", "sum of indicator weights")
    kpi(c2, "Risk", f["risk_label"], "band of the score")
    kpi(c3, "Checks", f"{len(f['checks_run'])} run · {len(f['checks_skipped'])} skipped", "on the claimed damage")
    if f["risk"] == "unknown":
        st.info("**Unknown risk** means some checks about the claimed damage could not run, so the system cannot "
                "say the risk is low. It is not a suspicion. "
                + " ".join(f"{c['check']}: {c['reason'].lower()}." for c in map(view.check_label, f["checks_skipped"])))
    st.write("")
    left, right = st.columns(2, gap="large")
    with left:
        md("<b>Document inconsistencies</b><div class='vc-muted'>Pieces that disagree in a way that does not point "
           "to fraud (for example, a quote for another event or two different quotes). Reported for the handler; "
           "never counted in the score.</div>")
        signal_cards(v["inconsistencies"], "#9CA3AF", "No document inconsistency found. Contradictions about the "
                     "claimed damage are listed under Suspicious indicators.")
    with right:
        md("<b>Suspicious indicators</b><div class='vc-muted'>Known fraud patterns about the claimed damage. "
           "Counted in the score; never proof.</div>")
        signal_cards(v["indicators"], "#86198F", "No suspicious indicator found by the checks that ran.")
    with st.expander("How to read the fraud score"):
        st.write(f["limitations"])
        if f["basis"]:
            st.caption(f"Basis for this claim: {f['basis']}")


def tab_photos(v: dict) -> None:
    p = v["photos"]
    md(f"<b>{esc(p['overall_label'])}</b>")
    st.info("Photos are checked for format, size and basic quality only. No damage-recognition model is used, "
            "so a photo is never treated as confirmation that the declared damage exists.")
    if not p["items"]:
        empty_state("No photo", "This claim has no photo attachment.")
        return
    for i in p["items"]:
        size = f"{i['width']:g} × {i['height']:g} px" if i["width"] and i["height"] else "size unknown"
        color = "#047857" if i["visual_status"] == "not_analysed" else "#B91C1C"
        md(f'<div class="vc-clause"><b>{esc(i["file"])}</b> '
           f'{chip(view.QUALITY_LABELS.get(i["quality"], view.humanize(i["quality"])), color, "#FFFFFF", "#E5E7EB")} '
           f'{chip("Content " + view.VISUAL_STATUS_LABELS.get(i["visual_status"], i["visual_status"]).lower(), "#4B5563", "#F3F4F6")}'
           f'<div class="vc-meta" style="margin-top:6px">{esc(i["format"] or "format unknown")} · {esc(size)} · '
           f'<code>{esc(i["evidence_id"])}</code></div></div>')


def tab_review(v: dict) -> None:
    r, d = v["review"], v["decision"]
    if r["needs_human_review"]:
        md("<b>Why a person must review this claim</b>")
        for item in r["reason_labels"]:
            md(f"<div style='margin:4px 0'>• {esc(item['label'])}</div>")
        if not r["reason_labels"]:
            md("<div class='vc-muted'>No specific reason recorded.</div>")
    else:
        st.success("Automatic decision: the rules did not require a human review.")
    st.write("")
    md("<b>Missing, unreadable or invalid evidence</b>")
    if r["problems"]:
        for p in r["problems"]:
            md(f'<div class="vc-sig" style="border-left-color:#B45309"><div class="x">{esc(p["statement"])}</div>'
               f'<div class="e"><code>{esc(p["evidence_id"])}</code> · '
               f'{esc(view.ERROR_STATE_LABELS.get(p["error_state"], p["error_state"]))}</div></div>')
    else:
        md("<div class='vc-muted'>None: every declared piece was present and readable.</div>")
    st.write("")
    md("<b>Processing stages</b>")
    for s in v["workflow"]:
        fg, bg, sym = STAGE_STYLE[s["status"]]
        md(f'<div style="margin:4px 0"><span class="vc-chip" style="color:{fg};background:{bg};border-color:{bg}">'
           f'{sym} {esc(STAGE_TEXT[s["status"]])}</span> <b>{esc(s["label"])}</b> '
           f'<span class="vc-meta">— {esc(s["detail"])}</span></div>')
    with st.expander("Technical details (original codes)"):
        st.markdown("**Decision codes**")
        st.json({"decision": d["decision"], "route": d["route"], "error_state": d["error_state"],
                 "review_reasons": r["reasons"], "citation_status": d["citation_status"],
                 "fraud_risk": v["fraud"]["risk"], "fraud_score": v["fraud"]["score"],
                 "checks_skipped": v["fraud"]["checks_skipped"], "visual_check": v["photos"]["overall"]})
        st.markdown("**Arbiter rule path**")
        for i, step in enumerate(d["rule_path"], start=1):
            st.markdown(f"{i}. {step}")
        st.markdown("**Citations**: " + (", ".join(f"`{c}`" for c in d["citations"]) or "—"))
        if d["validation_issues"]:
            st.markdown("**Citation-check issues**")
            for i in d["validation_issues"]:
                st.markdown(f"- `{i['code']}` — {i['message']}")
        st.download_button("Download decision (JSON)", json.dumps(d, indent=2, ensure_ascii=False),
                           file_name=f"{v['header']['claim_id']}-decision.json", mime="application/json",
                           key="dl_decision")


def ai_glance(ai: dict) -> str:
    llm = {"disabled": "AI extraction off", "not_performed": "AI extraction on, not needed for this file",
           "performed": "AI extraction: " + ", ".join(f"{d['status_label'].lower()}" for d in ai["llm_documents"])}
    ocr = {"disabled": "OCR off", "not_needed": "OCR on, no scanned PDF",
           "performed": "OCR: " + ", ".join(d["status_label"].lower() for d in ai["ocr_documents"])}
    text = f"{llm[ai['llm_state']]} · {ocr[ai['ocr_state']]}."
    if ai["human_confirmation_required"]:
        text += " AI- or OCR-derived values must be confirmed by a handler."
    return text


def tab_ai(v: dict) -> None:
    ai = v["ai"]
    st.info(ai["decision_boundary"], icon=":material/gavel:")
    if ai["human_confirmation_required"]:
        st.warning("This claim contains values proposed by the local model or read by OCR. A claims handler must "
                   "confirm them before they are relied on.", icon=":material/person_alert:")

    md("<b>Language-model extraction</b>")
    if ai["llm_state"] == "disabled":
        md('<div class="vc-muted">Disabled for this claim: only the deterministic extraction ran. The kit claims are '
           "processed deterministically; use <b>New claim</b> to process a file with the local model.</div>")
    elif ai["llm_state"] == "not_performed":
        md(f'<div class="vc-muted">Enabled ({esc(ai["llm_mode"])} mode) but not performed: no estimate needed it '
           "(in fallback mode the model runs only when the deterministic extraction misses the total, date or "
           "zone), or the claim has no readable estimate.</div>")
    for d in ai["llm_documents"]:
        with st.container(border=True):
            ok = d["status"] == "ok"
            md(f'<b>{esc(d["document"])}</b> &nbsp;'
               + chip(d["status_label"], "#047857" if ok else "#B45309", "#ECFDF5" if ok else "#FFFBEB"))
            facts = [("Mode / trigger", f'{ai["llm_mode"]} · {d["trigger"]}'),
                     ("Model", " · ".join(str(x) for x in (d["model"], d["parameter_size"], d["quantization"]) if x)
                      or "not reported"),
                     ("Model digest", (d["digest"] or "not reported")[:19] + ("…" if d["digest"] else "")),
                     ("Duration", f'{d["latency_ms"] / 1000:.1f} s' if d["latency_ms"] else "n/a"),
                     ("Fields", f'{d["proposed"]} proposed · {d["verified"]} verified · {d["rejected"]} rejected · '
                                f'{d["disputed"]} disputed'),
                     ("Human confirmation", "Required" if d["human_confirmation_required"] else "Not needed (no AI value kept)")]
            if d["detail"]:
                facts.append(("Detail", d["detail"]))
            md("".join(f'<div class="vc-meta">{esc(k)}: <b style="color:#111827">{esc(val)}</b></div>' for k, val in facts))
            for x in d["disputes"]:
                st.warning(f"Disputed {view.field_name(x['field']).lower()}: deterministic extraction {x['regex_value']} vs "
                           f"AI {x['ai_value']}. The claim goes to a handler.", icon=":material/compare_arrows:")

    st.write("")
    md("<b>OCR</b>")
    if ai["ocr_state"] == "disabled":
        md('<div class="vc-muted">Disabled for this claim. A PDF without a text layer is sent to a handler.</div>')
    elif ai["ocr_state"] == "not_needed":
        md('<div class="vc-muted">Enabled, not needed: no PDF without a usable text layer.</div>')
    for d in ai["ocr_documents"]:
        with st.container(border=True):
            good = d["status"] == "ok"
            md(f'<b>{esc(d["document"])}</b> &nbsp;'
               + chip(d["status_label"], "#047857" if good else "#B45309", "#ECFDF5" if good else "#FFFBEB"))
            pages = ", ".join(f'page {p["page"]} ({p["mean_confidence"]})' for p in d["pages"]) or "none"
            facts = [("Extraction method", "Tesseract OCR (no text layer in the PDF)"),
                     ("Engine", d["engine"] or "n/a"),
                     ("Languages used", ", ".join(d["languages_used"]) or "none"),
                     ("Missing language packs", ", ".join(d["languages_missing"]) or "none"),
                     ("Mean word confidence (Tesseract, 0-100)", d["mean_confidence"] if d["mean_confidence"] is not None else "n/a"),
                     ("Pages read (confidence)", pages),
                     ("Human review", "Required")]
            if d["detail"]:
                facts.append(("Detail", d["detail"]))
            md("".join(f'<div class="vc-meta">{esc(k)}: <b style="color:#111827">{esc(val)}</b></div>' for k, val in facts))
            if "fra" in d["languages_missing"]:
                md('<div class="vc-meta">The French language pack is not installed: French text is read with the '
                   "English model, so accented words may be misread.</div>")
            if d["unreadable"]:
                st.warning("The document could not be read: no value was taken from it.", icon=":material/visibility_off:")
            elif d["low_confidence"]:
                st.warning("Low OCR confidence: check every value against the document.", icon=":material/warning:")

    st.write("")
    md("<b>Where each value comes from</b>")
    rows = v["provenance"]
    if not rows:
        md('<div class="vc-muted">No value was extracted from a document.</div>')
    else:
        head = ("<tr><th>Field</th><th>Value</th><th>Extractor</th><th>Source</th><th>Reference</th>"
                "<th>Confidence</th><th>Status</th></tr>")
        body = ""
        for r in rows:
            conf = "—" if r["confidence"] is None else f'{r["confidence"]:.2f}'
            value = "" if r["value"] is None else r["value"]
            note = f'<br><span class="vc-meta">{esc(r["note"])}</span>' if r["note"] else ""
            body += (f'<tr><td>{esc(r["field"])}</td><td>{esc(value)}</td><td>{esc(r["extractor"])}</td>'
                     f'<td>{esc(r["source"])}</td><td><code>{esc(r["reference"])}</code></td><td>{esc(conf)}</td>'
                     f'<td>{esc(r["verification"])}{note}</td></tr>')
        md(f'<table class="vc-prov">{head}{body}</table>')
    md(f'<div class="vc-meta" style="margin-top:6px">{esc(ai["confidence_note"])}</div>')


def page_workspace(reg: dict) -> None:
    key = st.session_state.get("claim")
    if not key or key not in reg:
        page_title("Claim workspace", "Open a claim to see its decision, evidence and audit trail.")
        empty_state("No claim selected", "Pick a claim from the list, or process a new one.")
        c1, c2, _ = st.columns([1, 1, 3])
        c1.button("Browse claims", key="ws_browse", icon=":material/list_alt:", width="stretch",
                  on_click=go, args=("claims",))
        c2.button("New claim", key="ws_new", icon=":material/add:", width="stretch", on_click=go, args=("new",))
        return
    v = reg[key]["view"]
    st.button("All claims", key="ws_back", icon=":material/arrow_back:", type="tertiary", on_click=go, args=("claims",))
    if v.get("error"):
        st.error(v["error"])
        return
    h, d = v["header"], v["decision"]

    md(f'<div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap"><div class="vc-h1">{esc(h["claim_id"])}</div>'
       f'{status_chip(v["status"])}</div>'
       f'<div class="vc-lead">{esc(view.PERIL_LABELS.get(h["incident_type"], view.humanize(h["incident_type"]) or "Incident type not declared"))}'
       f' · declared {esc(eur(h["declared_amount_eur"]))} · incident {esc(h["incident_date"] or "date unknown")}'
       f' · policy {esc(h["policy_id"] or "not declared")} · {esc(reg[key]["source"])}</div>')
    if h["fatal_error"]:
        st.error(f"The claim could not be processed: {h['fatal_error']}")

    with st.container(border=True):
        md("<b>Processing workflow</b>")
        stepper(v["workflow"])

    left, right = st.columns([1.05, 1.6], gap="large")
    with left:
        decision_card(v)
        at_a_glance(v)
    with right:
        with st.container(border=True):
            md("<b>Why</b>")
            st.write(d["explanation"])
            if d["conclusions"]:
                md("<div class='vc-meta' style='margin:6px 0 2px 0'>Each conclusion and the evidence it cites "
                   "(click to open the sources)</div>")
            by_id = {e["evidence_id"]: e for e in v["evidences"]}
            clauses = {c["clause_id"]: c for c in v["clauses"]}
            for c in d["conclusions"]:
                with st.expander(c["label"]):
                    for cid in c["citations"]:
                        if cid in by_id:
                            md(f"<code>{esc(cid)}</code>")
                            evidence_card(by_id[cid])
                        elif cid in clauses:
                            md(f'<code>{esc(cid)}</code> <b>{esc(clauses[cid]["title"])}</b>'
                               f'<div style="margin:4px 0 8px 0">{esc(clauses[cid]["text"])}</div>')
                        st.write("")

    st.write("")
    tabs = st.tabs(list(WORKSPACE_TABS.values()), default=st.session_state.get("open_tab"))
    with tabs[0]:
        tab_evidence(v)
    with tabs[1]:
        tab_ai(v)
    with tabs[2]:
        tab_clauses(v)
    with tabs[3]:
        tab_fraud(v)
    with tabs[4]:
        tab_photos(v)
    with tabs[5]:
        tab_review(v)


# --------------------------------------------------------------------------- new claim

def add_processed(v: dict, source: str) -> str:
    extra = st.session_state.setdefault("extra", [])
    claim_id = v["header"]["claim_id"] if not v.get("error") else "error"
    key = f"{claim_id} · upload {len(extra) + 1}"
    extra.append({"key": key, "source": source, "origin": "session", "view": v})
    return key


def show_outcome(v: dict, key: str) -> None:
    if v.get("error"):
        st.error(v["error"])
        return
    if v["header"]["fatal_error"]:
        st.error(f"Input rejected: {v['header']['fatal_error']}")
        return
    row = view.summary_row(v)
    st.success(f"Processed {row['claim_id']}: {row['decision']} · {row['route']}.")
    md(status_chip(row["status"]))
    st.button("Open in workspace", key=f"open_{key}", icon=":material/arrow_forward:", type="primary",
              on_click=go, args=("workspace", key))


@st.cache_data(ttl=60, show_spinner=False)
def availability() -> dict:
    return view.availability()


LLM_MODES = {"off": "Off (deterministic only)", "fallback": "Fallback: only when the rules miss a field",
             "crosscheck": "Crosscheck: every estimate (slow)"}


def processing_options() -> tuple[str, bool]:
    with st.container(border=True):
        md("<b>Processing options</b>")
        av = availability()
        llm, ocr = av["llm"], av["ocr"]
        c1, c2 = st.columns(2)
        with c1:
            mode = st.selectbox("AI-assisted estimate extraction (local model)", list(LLM_MODES),
                                format_func=LLM_MODES.get, key="opt_llm", disabled=not llm["available"])
            if llm["available"]:
                md(f'<div class="vc-meta">Local model available: <b>{esc(llm["model"])}</b> '
                   f'({esc(llm.get("parameter_size") or "")} {esc(llm.get("quantization") or "")}) · digest '
                   f'<code>{esc((llm.get("digest") or "")[:12])}</code>. On this laptop a call takes about 40 s '
                   "(about 95 s for the first one).</div>")
            else:
                md(f'<div class="vc-meta">Local model not available ({esc(llm.get("reason"))}): processing runs '
                   "with the deterministic extraction only.</div>")
                mode = "off"
            if mode == "crosscheck":
                st.caption("Crosscheck calls the model for every estimate: expect about 40 s per document.")
        with c2:
            use_ocr = st.checkbox("OCR for PDFs without a text layer (Tesseract)", key="opt_ocr",
                                  disabled=not ocr["available"])
            if ocr["available"]:
                missing = f' · missing: {", ".join(ocr["languages_missing"])}' if ocr["languages_missing"] else ""
                md(f'<div class="vc-meta">{esc(ocr["engine"])} · languages: {esc(", ".join(ocr["languages_used"]))}'
                   f"{esc(missing)}</div>")
                if "fra" in ocr["languages_missing"]:
                    md('<div class="vc-meta">French documents will be read with the English model.</div>')
            else:
                md(f'<div class="vc-meta">OCR not available ({esc(ocr.get("reason") or ocr["status"])}).</div>')
                use_ocr = False
        md(f'<div class="vc-meta" style="margin-top:6px">{esc(view.DECISION_BOUNDARY)}</div>')
    return mode, bool(use_ocr)


def run_with_status(path: Path, claim_id: str | None, policies: Path | None, contract: Path | None, source: str,
                    llm_mode: str = "off", use_ocr: bool = False) -> None:
    from vericlaim.llm.provider import LLMConfig
    from vericlaim.ocr import OCRConfig
    steps = ["deterministic extraction"]
    if use_ocr:
        steps.append("OCR of scanned PDFs if any")
    if llm_mode != "off":
        steps.append(f"local model ({llm_mode}; about 40 s per estimate on CPU)")
    with st.status("Processing the claim: " + ", ".join(steps) + "…", expanded=False) as status:
        kwargs = {}
        if policies:
            kwargs["policies_path"] = policies
        if contract:
            kwargs["contract_path"] = contract
        if llm_mode != "off":
            kwargs["llm"] = LLMConfig.from_env(mode=llm_mode)
        if use_ocr:
            kwargs["ocr"] = OCRConfig(enabled=True)
        v = view.run(path, claim_id, **kwargs)
        failed = bool(v.get("error")) or bool(v.get("header", {}).get("fatal_error"))
        status.update(label="Processing failed" if failed else "Processing complete",
                      state="error" if failed else "complete")
    key = add_processed(v, source) if not v.get("error") and not v["header"]["fatal_error"] else ""
    st.session_state["last_outcome"] = (v, key)


def page_new() -> None:
    page_title("New claim", "Process a claim file with the same pipeline. Nothing leaves this machine.")
    llm_mode, use_ocr = processing_options()
    upload_tab, folder_tab = st.tabs(["Upload files", "Local claim folder"])
    with upload_tab:
        md("<div class='vc-muted'>Upload a <code>claim.json</code> or <code>claims.json</code> with its attachments "
           "(estimate .txt/.pdf, photos) and, optionally, a <code>policies.json</code>. Attachments are matched "
           "by file name; a referenced file that is not uploaded is reported as missing.</div>")
        files = st.file_uploader("Claim files", accept_multiple_files=True, key="uploads",
                                 type=sorted(s.lstrip(".") for s in view.ALLOWED_UPLOAD_SUFFIXES))
        claim_id = st.text_input("Claim ID (only if the file holds several claims)", key="upload_claim_id")
        if st.button("Process uploaded claim", key="upload_go", type="primary", icon=":material/play_arrow:"):
            if not files:
                st.session_state["last_outcome"] = ({"error": "Choose at least a claim JSON file to upload."}, "")
            else:
                try:
                    folder = Path(tempfile.mkdtemp(prefix="vericlaim-upload-"))
                    claim_file = view.save_uploads([(f.name, f.getvalue()) for f in files], folder)
                    _, policies, contract = resolve_source(claim_file)
                    run_with_status(claim_file, claim_id.strip() or None, policies, contract,
                                    f"upload: {claim_file.name}", llm_mode, use_ocr)
                except ValueError as exc:
                    st.session_state["last_outcome"] = ({"error": f"Upload rejected: {exc}"}, "")
    with folder_tab:
        md("<div class='vc-muted'>Path to a claim file or to a folder holding <code>claim.json</code> or "
           "<code>claims.json</code>, for example <code>data/synthetic-dataset</code>.</div>")
        path = st.text_input("Claim file or folder", placeholder="data/synthetic-dataset", key="folder_path")
        folder_claim = st.text_input("Claim ID (if the file holds several)", key="folder_claim_id")
        if st.button("Process folder", key="folder_go", type="primary", icon=":material/play_arrow:"):
            if not path.strip():
                st.session_state["last_outcome"] = ({"error": "Enter a claim file or a claim folder."}, "")
            else:
                try:
                    claim_file, policies, contract = resolve_source(Path(path.strip()))
                    run_with_status(claim_file, folder_claim.strip() or None, policies, contract,
                                    f"folder: {path.strip()}", llm_mode, use_ocr)
                except (FileNotFoundError, OSError) as exc:
                    st.session_state["last_outcome"] = ({"error": f"Input rejected: {exc}"}, "")
    if "last_outcome" in st.session_state:
        st.write("")
        with st.container(border=True):
            show_outcome(*st.session_state["last_outcome"])


# --------------------------------------------------------------------------- main

def main() -> None:
    st.set_page_config(page_title="VeriClaim · MIATECH", page_icon=":material/verified_user:", layout="wide",
                       initial_sidebar_state="collapsed")
    md(CSS)
    st.session_state.setdefault("page", "dashboard")
    sync_from_url()
    top_bar()
    with st.spinner("Loading claims…"):
        reg = registry()
    page = st.session_state["page"]
    if page == "dashboard":
        page_dashboard(reg)
    elif page == "claims":
        page_claims(reg)
    elif page == "workspace":
        page_workspace(reg)
    else:
        page_new()
    sync_to_url()
    md('<div class="vc-muted" style="margin-top:36px;border-top:1px solid #E6E8EC;padding-top:12px">'
       "MIATECH · HackShield Graduate Hackathon 2026 · VeriClaim prototype on synthetic data. Decisions are "
       "proposals for a claims handler, not real insurance decisions.</div>")


main()
