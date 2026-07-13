"""Self-contained HTML validation report for a generated fraud dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

BLUE, AQUA, YELLOW, VIOLET, RED, GREEN = "#2a78d6", "#1baf7a", "#eda100", "#4a3aa7", "#e34948", "#008300"
MUTED = "#898781"
GRID = "rgba(137,135,129,0.20)"
_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
               font=dict(family='system-ui, -apple-system, sans-serif', color=MUTED, size=13),
               margin=dict(l=60, r=20, t=10, b=60),
               xaxis=dict(gridcolor=GRID, linecolor=MUTED, tickfont=dict(color=MUTED)),
               yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=MUTED, tickfont=dict(color=MUTED)),
               legend=dict(font=dict(color=MUTED), orientation="h", y=1.12, x=0))


def _div(fig, first):
    fig.update_layout(**_LAYOUT)
    return pio.to_html(fig, include_plotlyjs=("inline" if first else False),
                       full_html=False, config={"displayModeBar": False})


def _concept_corr_fig(corr: dict, levels: dict, first=False):
    items = sorted(corr.items(), key=lambda kv: -abs(kv[1]))
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    # color by level; controls near 0 stand out
    lvl_color = {0: BLUE, 1: AQUA, 2: VIOLET}
    colors = [lvl_color.get(levels.get(n, 0), BLUE) for n in names]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=colors,
                           hovertemplate="%{x}: corr %{y:.2f}<extra></extra>"))
    fig.add_hrect(y0=-0.12, y1=0.12, fillcolor="rgba(137,135,129,0.12)", line_width=0)
    fig.update_yaxes(title_text="correlation with fraud", range=[-0.2, 0.9])
    fig.update_layout(height=340)
    return _div(fig, first)


def _typology_fig(counts: dict, recall: dict, first=False):
    typs = [k for k in counts if k != "legit"]
    fig = go.Figure()
    fig.add_bar(name="recall @ 5% budget", x=typs, y=[recall.get(t, 0) for t in typs],
                marker_color=BLUE, hovertemplate="%{x}: %{y:.2f}<extra></extra>")
    fig.update_yaxes(title_text="recall", range=[0, 1.05])
    fig.update_layout(height=300)
    return _div(fig, first)


def _baseline_fig(baselines: dict, first=False):
    names = list(baselines)
    fig = go.Figure()
    fig.add_bar(name="AUC", x=names, y=[baselines[n]["auc"] for n in names], marker_color=BLUE)
    fig.add_bar(name="AP", x=names, y=[baselines[n]["ap"] for n in names], marker_color=AQUA)
    fig.update_yaxes(title_text="score", range=[0, 1.05])
    fig.update_layout(barmode="group", height=300)
    return _div(fig, first)


def write_report(v: dict, levels: dict, out_dir: Path, name: str = "fraud_dataset") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_corr = _concept_corr_fig(v["concept_corr"], levels, first=True)
    fig_typ = _typology_fig(v["typology_counts"], v["typology_recall_at_5pct"])
    fig_base = _baseline_fig(v["baselines"])

    typ_rows = "".join(f"<tr><td class='name'>{k}</td><td>{val}</td></tr>"
                       for k, val in v["typology_counts"].items())
    html = _TEMPLATE.format(
        name=name, n=v["n"], fraud_rate=f"{v['fraud_rate']:.3f}",
        leak=f"{v['max_leakage']:.3f}",
        lr_auc=f"{v['baselines']['logistic_decision']['auc']:.3f}",
        gbm_auc=f"{v['baselines']['gbm_window']['auc']:.3f}",
        gbm_ap=f"{v['baselines']['gbm_window']['ap']:.3f}",
        typ_rows=typ_rows, fig_corr=fig_corr, fig_typ=fig_typ, fig_base=fig_base,
        first_party_recall=f"{v['typology_recall_at_5pct'].get('first_party', 0):.2f}",
    ).replace("%%CSS%%", _CSS)
    path = out_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return path


_CSS = """
:root { color-scheme: light dark; }
body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0; padding: 32px;
  background: #f9f9f7; color: #0b0b0b; line-height: 1.55; max-width: 900px; margin: 0 auto; }
h1 { font-size: 23px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 34px 0 8px; color: #52514e;
  border-bottom: 1px solid rgba(137,135,129,0.3); padding-bottom: 4px; }
.sub { color: #898781; font-size: 14px; margin-bottom: 12px; }
.meta { display: flex; flex-wrap: wrap; gap: 18px; font-size: 13px; color: #52514e; margin: 12px 0; }
.meta b { color: #0b0b0b; }
.note { color: #898781; font-size: 13px; margin: 4px 0 8px; }
.callout { border-left: 3px solid #008300; background: rgba(0,131,0,0.07); padding: 8px 14px;
  border-radius: 0 8px 8px 0; margin: 12px 0; font-size: 13.5px; }
table { border-collapse: collapse; font-size: 13px; } td { padding: 4px 14px 4px 0; }
td.name { color: #52514e; }
@media (prefers-color-scheme: dark) { body { background: #0d0d0d; color: #fff; }
  h2 { color: #c3c2b7; } .meta { color: #c3c2b7; } .meta b { color: #fff; } td.name { color: #c3c2b7; } }
"""

_TEMPLATE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>fraudgen · {name}</title><style>%%CSS%%</style></head><body>
<h1>fraudgen — {name}</h1>
<div class="sub">Synthetic transaction fraud dataset · validation report.</div>
<div class="meta">
  <span>sequences <b>{n}</b></span>
  <span>fraud rate <b>{fraud_rate}</b></span>
  <span>max single-feature leakage <b>{leak}</b> AUC</span>
  <span>logistic (decision) <b>{lr_auc}</b></span>
  <span>GBM (window) <b>{gbm_auc}</b> AUC · <b>{gbm_ap}</b> AP</span>
</div>
<div class="callout">The GBM on window aggregates beats logistic on the decision event alone
({gbm_auc} vs {lr_auc} AUC) — history is informative, as a sequence model should exploit.
First-party fraud recall at a 5% alert budget is <b>{first_party_recall}</b>: an irreducible
Bayes floor, by construction undetectable, testing calibration and honesty.</div>

<h2>Concept correlation with fraud (decorrelation audit)</h2>
<p class="note">Bars near the shaded ±0.12 band are <b>decorrelated controls</b> — concepts that occur
in both fraud and legit windows (bursts from real shopping, travel episodes). Their CAVs will
encode the concept, not the label; without them, every concept detector is a disguised fraud
detector. Colored by level (blue = row, teal = behavioral, violet = typology).</p>
{fig_corr}

<h2>Typologies and the Bayes floor</h2>
<p class="note">Recall of each planted typology at a fixed 5% alert budget for the GBM baseline.
first_party is designed to be undetectable.</p>
{fig_typ}
<table><tbody>{typ_rows}</tbody></table>

<h2>Baseline separation</h2>
<p class="note">The "must-beat" reference for any transaction-model architecture. A causal
TabBERT/transformer should beat the window-aggregate GBM, concentrated on the history-dependent
typologies (card testing bursts, ATO device/geo deviation).</p>
{fig_base}
</body></html>
"""
