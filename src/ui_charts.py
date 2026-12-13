"""Interactive Plotly versions of the app's charts (dark theme). Same content and colour meaning as the
matplotlib charts in src/explain.py, which the notebooks and the report keep using.
Red (#ff0051) raises and blue (#008bfb) lowers the log-odds of 'yes'."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import config as C
from .explain import _fmt_value, top_k

POS, NEG = "#ff0051", "#008bfb"
INK, MUTED, GRID = "#e6edf7", "#94a3b8", "rgba(255,255,255,.08)"
CONFIG = {"displayModeBar": False, "responsive": True}


def _layout(fig: go.Figure, title: str, height: int, xtitle: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK), x=0.01),
        height=height, margin=dict(l=10, r=20, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=12), hoverlabel=dict(bgcolor="#0f172a", bordercolor="#22d3ee", font_color=INK),
        transition=dict(duration=700, easing="cubic-in-out"),
    )
    fig.update_xaxes(title_text=xtitle, gridcolor=GRID, zerolinecolor="rgba(255,255,255,.35)", color=MUTED)
    fig.update_yaxes(gridcolor=GRID, color=INK)
    return fig


def lime_bar(lime_res: dict, top: int = 10) -> go.Figure:
    items = sorted(lime_res["weights"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:top][::-1]
    labels = [lime_res["conditions"][f] for f, _ in items]
    vals = [w for _, w in items]
    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h", marker=dict(color=[POS if v > 0 else NEG for v in vals],
                                                       line=dict(color="rgba(255,255,255,.35)", width=1)),
        hovertemplate="<b>%{y}</b><br>LIME weight: %{x:+.3f} log-odds<extra></extra>"))
    return _layout(fig, "LIME: local surrogate weights (top features)", 40 * len(items) + 110,
                   "LIME weight (change in log-odds of 'yes')")


def shap_waterfall(shap_res: dict, x: pd.DataFrame, top: int = 10) -> go.Figure:
    vals = shap_res["values"]
    order = top_k(vals, len(vals))
    main, rest = order[: top - 1], order[top - 1:]
    names = [f"{f} = {_fmt_value(f, x.iloc[0][f])}" for f in main] + [f"{len(rest)} other features"]
    contrib = [vals[f] for f in main] + [float(sum(vals[f] for f in rest))]
    base = shap_res["base_value"]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=["E[f(X)] baseline"] + names + ["f(x) this client"],
        x=[base] + contrib + [0], measure=["absolute"] + ["relative"] * len(contrib) + ["total"],
        increasing=dict(marker=dict(color=POS)), decreasing=dict(marker=dict(color=NEG)),
        totals=dict(marker=dict(color="#a855f7")),
        connector=dict(line=dict(color="rgba(255,255,255,.25)", dash="dot")),
        text=[f"{base:+.2f}"] + [f"{c:+.2f}" for c in contrib] + [f"{shap_res['model_pred']:+.2f}"],
        textposition="outside", textfont=dict(color=INK), cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{x:+.3f} log-odds<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    path = np.cumsum([base] + contrib)
    lo, hi = min(0.0, path.min()), max(0.0, path.max())
    pad = 0.18 * (hi - lo) + 0.1
    fig.update_xaxes(range=[lo - pad, hi + pad])
    return _layout(fig, "SHAP: contributions to the log-odds of 'yes'", 40 * (len(names) + 2) + 110,
                   "log-odds of 'yes'")


def comparison(lime_res: dict, shap_res: dict, top: int = 8) -> go.Figure:
    lw, sw = lime_res["weights"], shap_res["values"]
    feats = list(dict.fromkeys(top_k(lw, top) + top_k(sw, top)))
    feats = sorted(feats, key=lambda f: abs(sw[f]) + abs(lw[f]))[-top:]
    lt = sum(abs(v) for v in lw.values()) or 1.0
    st_ = sum(abs(v) for v in sw.values()) or 1.0
    fig = go.Figure()
    fig.add_bar(y=feats, x=[lw[f] / lt for f in feats], orientation="h", name="LIME", marker_color="#94a3b8",
                hovertemplate="<b>%{y}</b><br>LIME share: %{x:+.1%}<extra></extra>")
    fig.add_bar(y=feats, x=[sw[f] / st_ for f in feats], orientation="h", name="SHAP", marker_color="#22d3ee",
                hovertemplate="<b>%{y}</b><br>SHAP share: %{x:+.1%}<extra></extra>")
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"))
    fig.update_xaxes(tickformat="+.0%")
    return _layout(fig, "LIME vs SHAP on the same features", 46 * len(feats) + 150,
                   "Signed share of total |importance| within each method")


def what_if(feature: str, grid: np.ndarray, probs: np.ndarray, current: float, chosen: float, p_chosen: float,
            threshold: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid, y=probs, mode="lines", line=dict(color="#22d3ee", width=4, shape="linear"),
                             fill="tozeroy", fillcolor="rgba(34,211,238,.12)", name="P(yes)",
                             hovertemplate=f"{feature} = %{{x:.3f}}<br>P(yes) = %{{y:.1%}}<extra></extra>"))
    fig.add_hline(y=threshold, line=dict(color="#f59e0b", dash="dash"),
                  annotation_text=f"cut-off {threshold:.1%}", annotation_font_color="#f59e0b")
    fig.add_vline(x=current, line=dict(color="rgba(255,255,255,.5)", dash="dot"),
                  annotation_text="current value", annotation_font_color=MUTED)
    fig.add_trace(go.Scatter(x=[chosen], y=[p_chosen], mode="markers",
                             marker=dict(size=18, color="#ec4899", line=dict(color="#fff", width=2)),
                             name="what-if", hovertemplate="what-if: %{x:.3f} → %{y:.1%}<extra></extra>"))
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_layout(showlegend=False)
    return _layout(fig, f"How P(yes) changes with {C.SHORT_LABELS.get(feature, feature)} (other inputs fixed)",
                   380, C.FEATURE_LABELS.get(feature, feature))
