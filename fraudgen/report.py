"""Self-contained HTML validation report for a generated fraud dataset (v3)."""

from __future__ import annotations

from pathlib import Path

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


def _div(fig, first=False):
    fig.update_layout(**_LAYOUT)
    return pio.to_html(fig, include_plotlyjs=("inline" if first else False),
                       full_html=False, config={"displayModeBar": False})


def _band_fig(band: dict, levels: dict, first=False):
    items = sorted(band.items(), key=lambda kv: -kv[1]["abs_corr"])
    names = [k for k, _ in items]
    lvl_color = {0: BLUE, 1: AQUA, 2: VIOLET}
    fig = go.Figure()
    fig.add_bar(x=names, y=[b["hi"] - b["lo"] for _, b in items],
                base=[b["lo"] for _, b in items], marker_color="rgba(137,135,129,0.28)",
                marker_line_width=0, name="target band", hoverinfo="skip", width=0.6)
    fig.add_scatter(x=names, y=[b["abs_corr"] for _, b in items], mode="markers",
                    name="realized |corr|",
                    marker=dict(size=9,
                                color=[RED if b["leak"] else lvl_color.get(levels.get(n, 0), BLUE)
                                       for n, b in items],
                                line=dict(width=1, color="#fff"),
                                symbol=["x" if not b["in_band"] else "circle" for _, b in items]),
                    customdata=[[b["lift"], b["prevalence"], b["precision"]] for _, b in items],
                    hovertemplate="%{x}<br>|corr| %{y:.3f} · precision %{customdata[2]:.2f} · "
                                  "lift %{customdata[0]:.0f}× · prevalence %{customdata[1]:.1%}"
                                  "<extra></extra>")
    fig.update_yaxes(title_text="|corr(concept, fraud)|")
    fig.update_xaxes(tickangle=-55)
    fig.update_layout(height=430)
    return _div(fig, first)


def _provenance_fig(baselines: dict, first=False):
    provs = sorted({p for b in baselines.values()
                    for p in b.get("provenance_recall", {})})
    fig = go.Figure()
    colors = [BLUE, AQUA, YELLOW, VIOLET, GREEN, RED]
    for i, (name, b) in enumerate(baselines.items()):
        pr = b.get("provenance_recall", {})
        fig.add_bar(name=name, x=provs, y=[pr.get(p, None) for p in provs],
                    marker_color=colors[i % len(colors)])
    fig.update_yaxes(title_text="recall @ 1% alert budget", range=[0, 1.05])
    fig.update_layout(barmode="group", height=340)
    return _div(fig, first)


def _typology_fig(counts: dict, recall: dict, first=False):
    typs = [k for k in counts if k != "legit"]
    fig = go.Figure()
    fig.add_bar(name="recall @ 1% budget", x=typs, y=[recall.get(t, 0) for t in typs],
                marker_color=BLUE, hovertemplate="%{x}: %{y:.2f}<extra></extra>")
    fig.update_yaxes(title_text="recall", range=[0, 1.05])
    fig.update_layout(height=300)
    return _div(fig, first)


def _baseline_fig(baselines: dict, first=False):
    names = list(baselines)
    fig = go.Figure()
    fig.add_bar(name="AUC", x=names, y=[baselines[n]["auc"] for n in names], marker_color=BLUE)
    fig.add_bar(name="AP", x=names, y=[baselines[n]["ap"] for n in names], marker_color=AQUA)
    fig.add_bar(name="recall @ 0.5% FPR", x=names,
                y=[baselines[n]["recall_at_0.5pct_fpr"] for n in names], marker_color=YELLOW)
    fig.update_yaxes(title_text="score", range=[0, 1.05])
    fig.update_layout(barmode="group", height=320)
    return _div(fig, first)


def _fire_rows(fire: dict) -> str:
    rows = []
    for t, d in fire.items():
        cells = ", ".join(f"{c} <b>{r:.2f}</b>" for c, r in d.items())
        rows.append(f"<tr><td class='name'>{t}</td><td>{cells}</td></tr>")
    return "".join(rows)


def write_report(v: dict, levels: dict, out_dir: Path, name: str = "fraud_dataset") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gbm_name = max((k for k in v["baselines"] if k.startswith("gbm_lookback")),
                   key=lambda k: int(k.rsplit("_", 1)[1]))
    gbm = v["baselines"][gbm_name]
    novel = v["novel_gap"]
    novel_r = next(iter(novel["novel_recall"].values()), None)
    html = _TEMPLATE.format(
        name=name, n=v["n_events"], n_cust=v["n_customers"],
        fraud_true=f"{v['fraud_rate_true']:.4f}",
        fraud_rep=f"{v['fraud_rate_reported']:.4f}",
        cutoff=f"{v['cutoff_day']:.0f}",
        n_in_band=v["n_in_band"], n_concepts=v["n_concepts"],
        max_prec=f"{v['max_concept_precision']:.2f}",
        leaks=", ".join(v["concept_leaks"]) or "none",
        tree_auc=f"{v['max_leakage_tree_auc']:.3f}",
        cat_prec=f"{v['max_category_precision']:.2f}",
        fp_auc=f"{v['first_party_vs_legit_auc']:.3f}",
        maturity_test=f"{v['label_maturity']['test_fraud_reported_by_end']:.2f}",
        maturity_gap=f"{v['label_maturity']['auc_reported_vs_oracle_gap']:.3f}",
        novel_recall=f"{novel_r:.2f}" if novel_r is not None else "n/a",
        known_recall=f"{novel['known_mean_recall']:.2f}" if novel["known_mean_recall"] else "n/a",
        within_corr=f"{v['max_within_set_corr']:.3f}",
        gbm_auc=f"{gbm['auc']:.3f}", gbm_ap=f"{gbm['ap']:.3f}",
        fig_band=_band_fig(v["concept_band"], levels, first=True),
        fig_prov=_provenance_fig(v["baselines"]),
        fig_typ=_typology_fig(v["typology_counts"],
                              gbm["typology_recall"]),
        fig_base=_baseline_fig(v["baselines"]),
        fire_rows=_fire_rows(v.get("defining_fire_rate", {})),
        typ_rows="".join(f"<tr><td class='name'>{k}</td><td>{c}</td></tr>"
                         for k, c in v["typology_counts"].items()),
    ).replace("%%CSS%%", _CSS)
    path = out_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return path


_CSS = """
:root { color-scheme: light dark; }
body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0; padding: 32px;
  background: #f9f9f7; color: #0b0b0b; line-height: 1.55; max-width: 920px; margin: 0 auto; }
h1 { font-size: 23px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 34px 0 8px; color: #52514e;
  border-bottom: 1px solid rgba(137,135,129,0.3); padding-bottom: 4px; }
.sub { color: #898781; font-size: 14px; margin-bottom: 12px; }
.meta { display: flex; flex-wrap: wrap; gap: 18px; font-size: 13px; color: #52514e; margin: 12px 0; }
.meta b { color: #0b0b0b; }
.note { color: #898781; font-size: 13px; margin: 4px 0 8px; }
.callout { border-left: 3px solid #008300; background: rgba(0,131,0,0.07); padding: 8px 14px;
  border-radius: 0 8px 8px 0; margin: 12px 0; font-size: 13.5px; }
table { border-collapse: collapse; font-size: 13px; } td { padding: 4px 14px 4px 0; }
td.name { color: #52514e; white-space: nowrap; }
@media (prefers-color-scheme: dark) { body { background: #0d0d0d; color: #fff; }
  h2 { color: #c3c2b7; } .meta { color: #c3c2b7; } .meta b { color: #fff; } td.name { color: #c3c2b7; } }
"""

_TEMPLATE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>fraudgen · {name}</title><style>%%CSS%%</style></head><body>
<h1>fraudgen v3 — {name}</h1>
<div class="sub">Continuous-stream synthetic fraud dataset · validation report (temporal split at day {cutoff}).</div>
<div class="meta">
  <span>events <b>{n}</b></span>
  <span>customers <b>{n_cust}</b></span>
  <span>fraud rate <b>{fraud_true}</b> true · <b>{fraud_rep}</b> reported</span>
  <span>concepts in band <b>{n_in_band}/{n_concepts}</b> (strict)</span>
  <span>max concept precision <b>{max_prec}</b> (leaks: {leaks})</span>
  <span>max single-feature tree AUC <b>{tree_auc}</b></span>
  <span>max category precision <b>{cat_prec}</b></span>
</div>
<div class="callout">
<b>First-party floor:</b> a customer-disjoint discriminator between first-party fraud and
legit events scores AUC <b>{fp_auc}</b> (0.5 = truly undetectable, as designed).
<b>Label maturity:</b> only {maturity_test} of test-window fraud is reported by the end of the
window; training on reported vs true labels costs <b>{maturity_gap}</b> AUC.
<b>Novel typology</b> (test-window only): recall {novel_recall} vs {known_recall} mean for
known typologies — memorizing known patterns fails by construction.
</div>

<h2>Concept correlation bands — spec vs realized (strict, with precision ceiling)</h2>
<p class="note">Grey bar = target |corr| band; dot = realized (x = out of band, red = precision
above the leak ceiling). Hover for precision/lift/prevalence. Verification signals are strong
but never deterministic: every one has a legitimate twin pathway (CVV typos, AVS mismatches
after a move, 3-DS friction, magstripe-fallback terminals, hotel wifi, guest checkout).
Max within-manifest label correlation: <b>{within_corr}</b> (concept example sets are
label-matched, so a concept probe cannot be a fraud detector in disguise).</p>
{fig_band}

<h2>Technique × planted-signal matrix</h2>
<p class="note">Recall at a 1% alert budget per <i>signal provenance</i>. The lookback ablation
(8 vs 64 events) isolates long-baseline signals: ATO, bust-out ramps and CPP cohorts need
history; card-testing bursts do not. <code>none</code> = first-party fraud (the Bayes floor);
<code>novel_pattern</code> appears only after the train/test cutoff.</p>
{fig_prov}

<h2>Typologies</h2>
<p class="note">Counts and recall at a 1% alert budget for the long-lookback GBM.</p>
{fig_typ}
<table><tbody>{typ_rows}</tbody></table>

<h2>Baseline separation</h2>
<p class="note">Temporal split, trained on <i>reported</i> labels, evaluated on <i>true</i>
labels. GBM (lookback 64): AUC {gbm_auc}, AP {gbm_ap} — the must-beat reference for any
sequence model (add <code>--transformer</code> to include the causal-transformer baseline).</p>
{fig_base}

<h2>Defining-concept realized fire rates</h2>
<p class="note">Per typology: how often each template defining concept actually fires on that
typology's events. Attribution methods are graded against <code>defines_realized</code>
(template ∩ realized), never against the raw template.</p>
<table><tbody>{fire_rows}</tbody></table>
</body></html>
"""
