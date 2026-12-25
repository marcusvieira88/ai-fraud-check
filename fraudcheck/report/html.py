"""Static HTML report: one file, no server, no JavaScript."""
from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import pandas as pd

from fraudcheck.common import REPORTS_DIR
from fraudcheck.report import metrics as m
from fraudcheck.storage.db import Store

CSS = """
:root { --bg:#fbfaf8; --fg:#1f2328; --muted:#5b6470; --line:#e3e1dc; --card:#ffffff;
        --good:#1a7f37; --bad:#c4321d; --accent:#2f5fb3; --bar:#9db5e0; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
        --bg:#16181c; --fg:#e7e9ec; --muted:#9aa3ad; --line:#2c3037; --card:#1d2025;
        --good:#4ac26b; --bad:#ff7b66; --accent:#7aa2f7; --bar:#3d5a8f; } }
:root[data-theme="dark"] { --bg:#16181c; --fg:#e7e9ec; --muted:#9aa3ad; --line:#2c3037; --card:#1d2025;
        --good:#4ac26b; --bad:#ff7b66; --accent:#7aa2f7; --bar:#3d5a8f; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
       font:15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1100px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; } h2 { font-size: 20px; margin: 40px 0 8px; }
h3 { font-size: 16px; margin: 24px 0 8px; } p.muted, .muted { color: var(--muted); }
.cards { display:grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }
.card { background: var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }
.card .v { font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; }
.card .k { color: var(--muted); font-size: 13px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; background: var(--card); font-variant-numeric: tabular-nums; }
th, td { padding: 6px 10px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--muted); font-weight: 600; font-size: 13px; }
td.bar { position: relative; }
td.bar span.fill { position:absolute; left:0; top:4px; bottom:4px; background: var(--bar); opacity:.55; border-radius:3px; }
td.bar span.t { position: relative; }
.good { color: var(--good); } .bad { color: var(--bad); }
code { font-size: 13px; }
"""


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _table(df: pd.DataFrame, fmt=None, bars: bool = False) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in [df.index.name or ""] + list(df.columns))
    body = []
    for idx, row in df.iterrows():
        cells = [f"<td>{html.escape(str(idx))}</td>"]
        for v in row:
            text = fmt(v) if fmt else str(v)
            if bars and isinstance(v, float):
                cells.append(f'<td class="bar"><span class="fill" style="width:{100 * v:.0f}%"></span>'
                             f'<span class="t">{text}</span></td>')
            else:
                cells.append(f"<td>{html.escape(text)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _cards(s: dict) -> str:
    items = [
        ("Fraud caught (users)", _pct(s["recall_any_action"]), "any action other than approve"),
        ("Precision of actions", _pct(s["precision_any_action"]), "flagged users who are fraud"),
        ("Honest users with friction", str(s["honest_with_friction"]), f"{s['honest_blocked']} blocked"),
        ("Bad attributions rejected", _pct(s["attribution_recall"]), f"precision {_pct(s['attribution_precision'])}"),
        ("Fraud paid out", f"${s['fraud_paid']:.2f}", "cashouts of approved fraudsters"),
        ("Fraud payout stopped", f"${s['fraud_stopped']:.2f}", "held, reviewed or blocked"),
    ]
    return '<div class="cards">' + "".join(
        f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div><div class="muted">{d}</div></div>'
        for k, v, d in items) + "</div>"


def _run_section(store: Store, run: str) -> tuple[str, dict]:
    dec = m.load_run(store, run)
    s = m.summarize(dec)
    honest_fp = (dec["segment"] == "honest") & (dec["action"] != "approve")
    missed = dec[(dec["fraud"]) & (~dec["caught"])].sort_values("score", ascending=False)
    missed_tbl = missed[["segment", "score", "action"]].head(12).copy()
    missed_tbl["reasons"] = missed["reasons"].head(12).apply(lambda r: "; ".join(r) or "(none)")
    missed_tbl.index.name = "user"
    fp_reasons = m.top_reasons(dec, honest_fp)
    seg = m.segment_table(dec)
    seg.index.name = "segment"
    layers = m.layer_table(dec)
    layers.index.name = "segment"
    parts = [
        f"<h3>Run <code>{html.escape(run)}</code></h3>",
        _cards(s),
        "<h3>Outcome per segment</h3>",
        "<p class='muted'><b>caught</b> = right outcome: honest users are never counted as caught; "
        "for attribution fraud it means the attribution was rejected (the user may be fine).</p>",
        _table(seg),
        "<h3>Which layer sees which fraud</h3>",
        "<p class='muted'>Share of each segment with layer score ≥ 0.5. The honest row is the false-positive rate "
        "of each layer.</p>",
        _table(layers.rename(columns=str.upper), fmt=_pct, bars=True),
        "<h3>Why honest users got friction (false positives)</h3>",
        ("<ul>" + "".join(f"<li><code>{html.escape(r)}</code>: {n}</li>" for r, n in fp_reasons) + "</ul>")
        if fp_reasons else "<p>None.</p>",
        "<h3>Fraud that got through (highest scores first)</h3>",
        _table(missed_tbl) if len(missed_tbl) else "<p class='good'>Nothing missed.</p>",
    ]
    return "\n".join(parts), s


RUN_NOTES = """
<p class="muted">Run names used by <code>make demo</code>: <code>rules_only</code> = no AI;
<code>rules_plus_anomaly</code> / <code>before_feedback</code> = rules + Isolation Forest (no labels needed);
<code>logistic_*</code> = rules + Logistic Regression; <code>boosting_*</code> = rules + Gradient Boosting.
Both supervised models are trained on the same week-1 labels.
<code>*_default_thr</code> uses the thresholds from <code>config/rules.yaml</code>, <code>*_tuned_thr</code> the
thresholds tuned by the feedback loop, so each pair separates what the <b>model</b> adds from what
<b>threshold tuning</b> adds.</p>
"""


def _segment_comparison(store: Store, runs: list[str]) -> str:
    """Users caught per segment, one column per run: shows WHICH fraud each model adds."""
    cols = {}
    for run in runs:
        d = m.load_run(store, run)
        caught = d.groupby("segment")["caught"].sum().astype(int)
        size = d.groupby("segment").size()
        col = {seg: f"{caught[seg]}/{size[seg]}" for seg in size.index if seg != "honest"}
        col["honest with friction"] = str(int(((d["segment"] == "honest") & (d["action"] != "approve")).sum()))
        cols[run] = col
    df = pd.DataFrame(cols)
    order = [s for s in m.FRAUD_SEGMENTS if s in df.index] + ["honest with friction"]
    df = df.reindex(order)
    df.index.name = "segment (caught / users)"
    return "<h3>Caught per segment, all runs</h3>" + _table(df)


def build_report(worlds: list[str], out: Path | None = None) -> Path:
    sections, compare = [], []
    for world in worlds:
        store = Store(world)
        runs = store.query("SELECT run, MIN(created_at) AS t FROM decisions GROUP BY run ORDER BY t")["run"].tolist()
        sections.append(f"<h2>World <code>{html.escape(world)}</code></h2>")
        if not runs:
            sections.append("<p class='muted'>No decision runs yet.</p>")
        else:
            sections.append(_segment_comparison(store, runs))
        for run in runs:
            body, s = _run_section(store, run)
            sections.append(body)
            compare.append({"world / run": f"{world} / {run}", "fraud caught": _pct(s["recall_any_action"]),
                            "precision": _pct(s["precision_any_action"]),
                            "review+block recall": _pct(s["recall_review_block"]),
                            "honest w/ friction": s["honest_with_friction"], "honest blocked": s["honest_blocked"],
                            "fraud paid": f"${s['fraud_paid']:.2f}"})
    cmp_df = pd.DataFrame(compare).set_index("world / run") if compare else pd.DataFrame()
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Fraud check report</title>
<style>{CSS}</style></head><body><main>
<h1>Fraud check report</h1>
<p class="muted">Generated {datetime.now():%Y-%m-%d %H:%M}. Simulated users only. Ground truth is used here
for evaluation and is never read by the checks.</p>
<h2>Runs compared</h2>
{RUN_NOTES}
{_table(cmp_df) if len(cmp_df) else "<p>No runs.</p>"}
{''.join(sections)}
</main></body></html>"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = out or REPORTS_DIR / "report.html"
    out.write_text(doc)
    return out
