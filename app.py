"""Streamlit web app: explainable term-deposit subscription predictor.

Loads the saved model and explainer artifacts from ./artifacts and NEVER retrains.
Run locally:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import html
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import config as C
from src import explain as E
from src import ui_charts as UC
from src import ui_fx as FX
from src.validation import HARD_LIMITS, INTEGER_FEATURES, validate

st.set_page_config(page_title="Explainable Term-Deposit Predictor", page_icon="🏦", layout="wide")

# ------------------------------------------------------------------ visual layer (CSS + JS effects)
st.markdown(FX.css(), unsafe_allow_html=True)
st.html(FX.js(), unsafe_allow_javascript=True)

# ------------------------------------------------------------------ friendly labels for category codes
PRETTY = {
    "admin.": "Admin", "blue-collar": "Blue-collar", "self-employed": "Self-employed",
    "basic.4y": "Basic (4 years)", "basic.6y": "Basic (6 years)", "basic.9y": "Basic (9 years)",
    "high.school": "High school", "professional.course": "Professional course",
    "university.degree": "University degree", "cellular": "Mobile phone", "telephone": "Landline",
    "nonexistent": "No previous campaign", "failure": "Failure", "success": "Success",
    "jan": "January", "feb": "February", "mar": "March", "apr": "April", "may": "May", "jun": "June",
    "jul": "July", "aug": "August", "sep": "September", "oct": "October", "nov": "November", "dec": "December",
    "mon": "Monday", "tue": "Tuesday", "wed": "Wednesday", "thu": "Thursday", "fri": "Friday",
}


def pretty(v) -> str:
    v = str(v)
    return PRETTY.get(v, v.replace(".", " ").replace("-", " ").capitalize())


def show_value(f, v) -> str:
    """Readable value: category codes are prettified, numbers are shown as they are."""
    return pretty(v) if f in C.CATEGORICAL_FEATURES else E._fmt_value(f, v)


HELP = {
    "age": "The client's age in years.",
    "default": "Whether the client has credit in default. 'Unknown' is common in the data.",
    "housing": "Whether the client has a housing loan.",
    "loan": "Whether the client has a personal loan.",
    "contact": "How the client was contacted in this campaign.",
    "month": "Month of the most recent call in this campaign.",
    "day_of_week": "Weekday of the most recent call.",
    "campaign": "How many times the client has been called in this campaign, including the last call.",
    "previous": "How many times the client was contacted before this campaign. Use 0 if never.",
    "poutcome": "Result of the previous campaign. Must be 'No previous campaign' when previous contacts = 0.",
    "pdays": "Days since the client was last contacted in a previous campaign. 999 means never contacted.",
    "emp_var_rate": "Quarterly employment variation rate (Portugal). Negative = shrinking employment.",
    "cons_price_idx": "Monthly consumer price index.",
    "cons_conf_idx": "Monthly consumer confidence index (negative = pessimistic consumers).",
    "euribor3m": "Euribor 3-month interest rate at the time of the call (%).",
    "nr_employed": "Number of employed people in the economy, in thousands (quarterly).",
}
WHAT_IF_FEATURES = ["euribor3m", "nr_employed", "emp_var_rate", "cons_conf_idx", "cons_price_idx", "age", "campaign"]


# ------------------------------------------------------------------ cached resources
def _code_version() -> str:
    """Fingerprint of the explanation code and saved artifacts. It is part of every cache key below, so after a
    new version is deployed (Streamlit Cloud updates a running app in place) no cached bundle or result from the
    old version is reused."""
    h = hashlib.md5()
    for path in [Path(E.__file__), *sorted(C.ARTIFACTS.glob("*.pkl")), *sorted(C.ARTIFACTS.glob("*.joblib")),
                 C.ARTIFACTS / "metadata.json"]:
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


CODE_VERSION = _code_version()


@st.cache_resource(show_spinner="Loading saved model and explainers…")
def get_bundle(code_version: str):
    return E.load_bundle()


@st.cache_data
def get_examples():
    return pd.read_csv(C.ARTIFACTS / "example_inputs.csv", index_col=0)


def to_frame(raw: dict) -> pd.DataFrame:
    x = pd.DataFrame([raw], columns=C.FEATURES)
    for f in C.NUMERIC_FEATURES:
        x[f] = x[f].astype(float)
    for f in C.CATEGORICAL_FEATURES:
        x[f] = x[f].astype(str)
    return x


@st.cache_data(show_spinner=False, max_entries=64)
def cached_explain(raw_items: tuple, seed: int, code_version: str) -> dict:
    return E.explain_all(get_bundle(code_version), to_frame(dict(raw_items)), seed=seed)


@st.cache_data(show_spinner=False, max_entries=128)
def what_if_curve(raw_items: tuple, feature: str, grid: tuple, code_version: str) -> np.ndarray:
    x = to_frame(dict(raw_items))
    xs = pd.concat([x] * len(grid), ignore_index=True)
    xs[feature] = np.asarray(grid, dtype=float)
    return get_bundle(code_version).predict_proba_df(xs)


bundle = get_bundle(CODE_VERSION)
meta = bundle.metadata
examples = get_examples()
cats = bundle.categories

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("ℹ️ About the model")
    st.markdown(
        f"**Model:** {meta['model_name']} (tuned with 5-fold CV)  \n"
        f"**Task:** predict whether a bank client subscribes to a term deposit after a marketing call.  \n"
        f"**Data:** UCI Bank Marketing (Portugal, 2008–2010), {meta['n_train']:,} training clients."
    )
    tm = meta["test_metrics"]
    c1, c2 = st.columns(2)
    c1.metric("Test ROC-AUC", f"{tm['ROC-AUC']:.3f}")
    c2.metric("Test PR-AUC", f"{tm['PR-AUC']:.3f}")
    c1.metric("Test recall", f"{tm['Recall']:.2f}")
    c2.metric("Test precision", f"{tm['Precision']:.2f}")
    st.caption(f"Decision threshold: {bundle.threshold:.3f} ({meta['threshold_method']}). "
               f"Base rate of subscription: {meta['train_positive_rate']:.1%}.")
    st.divider()
    st.subheader("⚙️ Explanation settings")
    lime_seed = st.number_input("LIME random seed", min_value=0, max_value=10_000, value=C.RANDOM_STATE, step=1,
                                help="LIME samples random neighbours; the seed makes a run reproducible.")
    st.caption(f"LIME: {meta['lime_num_samples']:,} perturbation samples, all 19 features.  \n"
               f"SHAP: TreeExplainer (interventional), {meta['shap_background_size']} background clients.  \n"
               f"Explainers: {meta.get('_explainer_source', 'loaded')}.  \n"
               "Both explain the **log-odds of 'yes'** (the model's raw score).")

# ------------------------------------------------------------------ header (Three.js scene behind the title)
st.markdown(FX.HERO, unsafe_allow_html=True)


# ------------------------------------------------------------------ example loader
def key(f):
    return f"in_{f}"


def load_values(values: dict):
    for f in C.FEATURES:
        v = values[f]
        if f in C.NUMERIC_FEATURES:
            v = int(v) if f in INTEGER_FEATURES else float(v)
        st.session_state[key(f)] = v


if "initialised" not in st.session_state:
    load_values(meta["defaults"])
    st.session_state["initialised"] = True

example_labels = ["Typical client (most common values)"] + [
    f"Held-out test client #{i}: {int(r.age)}-year-old {pretty(r.job).lower()} "
    f"(actual outcome: {'yes' if r.actual_y == 1 else 'no'})"
    for i, r in examples.iterrows()
]


def on_example_change():
    choice = st.session_state["example_choice"]
    if choice == example_labels[0]:
        load_values(meta["defaults"])
    else:
        idx = int(choice.split("#")[1].split(":")[0])
        load_values(examples.loc[idx].to_dict())
    st.session_state.pop("last_input", None)


st.selectbox("**Start from an example** (optional), then edit any field below:", example_labels,
             key="example_choice", on_change=on_example_change,
             help="Examples are real clients from the held-out test set that the model never saw in training.")


# ------------------------------------------------------------------ input form
def num_input(col, f, step):
    lo, hi = HARD_LIMITS[f]
    is_int = f in INTEGER_FEATURES
    return col.number_input(C.FEATURE_LABELS[f], min_value=int(lo) if is_int else float(lo),
                            max_value=int(hi) if is_int else float(hi), step=step, key=key(f),
                            format=None if is_int else "%.3f", help=HELP.get(f))


def cat_input(col, f):
    return col.selectbox(C.FEATURE_LABELS[f], cats[f], key=key(f), format_func=pretty, help=HELP.get(f))


with st.form("client_form", border=True):
    t1, t2, t3, t4 = st.tabs(["👤 Client profile", "📞 This campaign", "🕑 Previous campaign", "📈 Economy"])
    with t1:
        a, b, c, d = st.columns(4)
        num_input(a, "age", 1)
        cat_input(b, "job")
        cat_input(c, "marital")
        cat_input(d, "education")
        a, b, c, _ = st.columns(4)
        cat_input(a, "default")
        cat_input(b, "housing")
        cat_input(c, "loan")
    with t2:
        a, b, c, d = st.columns(4)
        cat_input(a, "contact")
        cat_input(b, "month")
        cat_input(c, "day_of_week")
        num_input(d, "campaign", 1)
    with t3:
        a, b, c = st.columns(3)
        num_input(a, "previous", 1)
        cat_input(b, "poutcome")
        num_input(c, "pdays", 1)
        st.caption("If the client was never contacted before: previous contacts = 0, outcome = "
                   "'No previous campaign' and days = 999.")
    with t4:
        a, b, c, d, e = st.columns(5)
        num_input(a, "emp_var_rate", 0.1)
        num_input(b, "cons_price_idx", 0.01)
        num_input(c, "cons_conf_idx", 0.1)
        num_input(d, "euribor3m", 0.01)
        num_input(e, "nr_employed", 1.0)
        st.caption("These describe the Portuguese economy when the call was made. Picking an example fills them in "
                   "with real values from that period.")
    st.caption("All four tabs are used for the prediction. Values you do not change keep the example's values.")
    submitted = st.form_submit_button("🔮 Predict and explain", type="primary", width="stretch")

# ------------------------------------------------------------------ validation
if submitted:
    raw = {f: st.session_state[key(f)] for f in C.FEATURES}
    errors, warns = validate(raw, meta)
    if errors:
        st.session_state.pop("last_input", None)
        st.error("**Please fix the input before predicting:**\n\n" + "\n".join(f"- {m}" for m in errors))
        st.stop()
    st.session_state["last_input"] = (raw, warns)

if "last_input" not in st.session_state:
    st.info("👆 Fill in the form (or pick an example) and press **Predict and explain**.")
    st.stop()

raw, warns = st.session_state["last_input"]
for msg in warns:
    st.warning(msg)

raw_items = tuple((f, raw[f]) for f in C.FEATURES)
x = to_frame(raw)
with st.spinner("Computing prediction, LIME and SHAP explanations…"):
    res = cached_explain(raw_items, int(lime_seed), CODE_VERSION)

lime_r, shap_r = res["lime"], res["shap"]
agr = res["agreement_period"]          # LIME vs SHAP with the 7 period features counted as one factor
agr19 = res["agreement"]               # same comparison on all 19 features
p = res["prob_yes"]
thr = res["threshold"]
base_rate = meta["train_positive_rate"]
fid = lime_r["fidelity_r2"]
band = E.fidelity_band(fid)
run_id = hashlib.md5(repr((raw_items, int(lime_seed))).encode()).hexdigest()[:10]

# ------------------------------------------------------------------ prediction
st.header("Prediction")
likely = bool(res["pred_label"])
colour = "#22c55e" if likely else "#f59e0b"
verdict = "Likely to subscribe" if likely else "Unlikely to subscribe"
icon = "✅" if likely else "⛔"
times = p / base_rate if base_rate else float("nan")
burst = f'<span class="fx-burst" data-id="{run_id}"></span>' if likely else ""

v_col, f_col = st.columns([1.2, 1])
with v_col:
    st.markdown(f"""
<div class="flip"><div class="flip-inner">
 <div class="flip-front card"><div>ANALYSING CLIENT</div><div class="scanbar"></div></div>
 <div class="flip-back card fx-tilt" data-tilt="8">{burst}
  <div class="verdict" style="color:{colour};text-shadow:0 0 22px {colour}">{icon} {verdict}</div>
  <p class="verdict-sub">Flagged when the chance is above the decision cut-off of {thr:.1%}.</p>
  <div class="vrow">
   <div class="ring3d" style="--p:{p * 100:.2f};--c:{colour}">
     <div class="ring-orbit"></div><div class="ring-orbit o2"></div>
     <div class="ring"></div>
     <div class="ring-thr" style="transform:rotate({thr * 360:.1f}deg)"></div>
     <div class="ring-center"><div class="ring-val"><span class="fx-count" data-to="{p * 100:.1f}" data-dec="1"
       data-delay="1100">{p * 100:.1f}</span>%</div><div class="ring-lbl">chance of yes</div></div>
   </div>
   <div class="depth" style="flex:1;min-width:180px">
     <p class="verdict-sub" style="font-size:1.05rem;color:#e6edf7">About <b style="color:{colour}">{times:.1f}×</b>
       the average client ({base_rate:.1%}).</p>
     <p class="verdict-sub">White tick on the ring = decision cut-off ({thr:.1%}).</p>
     <p class="verdict-sub">Model: {html.escape(meta['model_name'])}, explained with LIME and SHAP.</p>
   </div>
  </div>
 </div>
</div></div>
""", unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("Subscribe?", "YES" if likely else "NO")
    b.metric("P(yes)", f"{p:.1%}")
    c.metric("P(no)", f"{1 - p:.1%}")
    d.metric("Cut-off", f"{thr:.1%}", help="Decision threshold (Youden's J on out-of-fold training predictions).")

with f_col:
    s = shap_r["values"]
    up = sorted([f for f in s if s[f] > 0], key=lambda f: -s[f])[:3]
    down = sorted([f for f in s if s[f] < 0], key=lambda f: s[f])[:3]
    vmax = max([abs(s[f]) for f in up + down] or [1.0])

    def factor_rows(fs, cls):
        if not fs:
            return '<p class="verdict-sub">None.</p>'
        return "".join(
            f'<div class="factor {cls}" style="animation-delay:{0.9 + i * 0.12:.2f}s">'
            f'<div class="bar" style="width:{abs(s[f]) / vmax * 100:.0f}%;animation-delay:{1.0 + i * 0.12:.2f}s"></div>'
            f'<span><b>{html.escape(C.SHORT_LABELS[f].capitalize())}</b> '
            f'<span class="val">= {html.escape(show_value(f, x.iloc[0][f]))}</span></span>'
            f'<span>{s[f]:+.2f}</span></div>' for i, f in enumerate(fs))

    trust_colour = {"excellent": "#22c55e", "good": "#22c55e", "moderate": "#f59e0b", "poor": "#f43f5e"}[band]
    agr_colour = "#22c55e" if agr["topk_agreement"] >= 2 / 3 else "#f59e0b" if agr["shared"] else "#f43f5e"
    st.markdown(f"""
<div class="card fx-tilt" data-tilt="7">
  <p style="font-weight:800;margin:0 0 .5rem 0;font-size:1.05rem">Main reasons (SHAP, log-odds)</p>
  <p style="margin:.2rem 0">🔺 Pushing towards <b>yes</b></p>{factor_rows(up, "up")}
  <p style="margin:.6rem 0 .2rem 0">🔻 Pushing towards <b>no</b></p>{factor_rows(down, "down")}
  <p style="margin:.8rem 0 .3rem 0;font-weight:800">How much to trust the explanation</p>
  <span class="pill" style="color:#22c55e">SHAP: exact (error {shap_r['abs_error']:.0e})</span>
  <span class="pill" style="color:{trust_colour}">LIME fit R² = {fid:.2f} ({band})</span>
  <span class="pill" style="color:{agr_colour}" title="Economic period (month, contact, 5 indicators) counted as one factor">Top-3 agreement {len(agr['shared'])}/3</span>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ details in tabs
tab_sum, tab_why, tab_agr, tab_wi, tab_lim = st.tabs(
    ["📝 Plain-language summary", "🔍 LIME & SHAP explanations", "🤝 Do the methods agree?", "🎛️ What-if explorer",
     "⚠️ Limitations & input"], key="result_tabs")

with tab_sum:
    st.header("What does this mean? (plain-language summary)")
    with st.container(key="fx_type"):
        st.markdown(E.plain_language(res, x))
    st.caption("The other tabs show the full LIME and SHAP explanations, their diagnostics, how well the two "
               "methods agree, and a what-if explorer.")

with tab_why:
    st.header("Local explanations")
    st.caption(f"Both methods explain the same output: the model's **log-odds of 'yes'** for this client, "
               f"f(x) = log(P / (1 − P)) = {shap_r['model_pred']:+.3f}, which corresponds to P(yes) = {p:.1%}. "
               "Contributions are expressed on the 19 original input features (one-hot columns are mapped back to "
               "their feature). **Red raises** and **blue lowers** the chance of 'yes'. Hover over a bar for its "
               "exact value.")
    l_col, s_col = st.columns(2)
    with l_col:
        st.subheader("LIME")
        st.plotly_chart(UC.lime_bar(lime_r), config=UC.CONFIG, key="lime_chart")
        st.caption("Each bar is the weight of a condition in LIME's local linear surrogate (change in log-odds). "
                   "Month, contact channel and the five economic indicators are varied together (as real "
                   "combinations from the data), so read their bars as one economic-period effect.")
    with s_col:
        st.subheader("SHAP")
        st.plotly_chart(UC.shap_waterfall(shap_r, x), config=UC.CONFIG, key="shap_chart")
        st.caption("Starts from the average prediction E[f(X)] over the background clients and adds each feature's "
                   "contribution to reach this client's log-odds f(x) (purple bars). Scale: log-odds, not "
                   "probability.")

    st.header("Explanation diagnostics")
    l_col, s_col = st.columns(2)
    with l_col:
        st.subheader("LIME diagnostics")
        st.metric("Local weighted fidelity (R²)", f"{fid:.3f}", help="1 = the surrogate fits the model perfectly.")
        st.dataframe(pd.DataFrame({
            "quantity": ["Output scale", "Black-box model prediction f(x)", "Local surrogate prediction at this client",
                         "|model − surrogate|", "Surrogate intercept", "Same two predictions as P(yes)"],
            "value": ["log-odds of 'yes'", f"{lime_r['model_pred']:+.4f}", f"{lime_r['surrogate_pred']:+.4f}",
                      f"{abs(lime_r['model_pred'] - lime_r['surrogate_pred']):.4f}", f"{lime_r['intercept']:+.4f}",
                      f"{E.sigmoid(lime_r['model_pred']):.1%} vs {E.sigmoid(lime_r['surrogate_pred']):.1%}"],
        }), hide_index=True, width="stretch")
        st.caption(f"R² measures how well the weighted linear surrogate fits the black box on the perturbed "
                   f"neighbourhood (1 = perfect). Course-notes bands (Ch19): > 0.9 excellent, 0.7–0.9 good, "
                   f"0.5–0.7 moderate, < 0.5 poor; an explanation with R² < 0.7 should not be trusted. "
                   f"This one: **{band}**.")
    with s_col:
        st.subheader("SHAP diagnostics")
        st.metric("Absolute reconstruction error", f"{shap_r['abs_error']:.2e}",
                  help="|baseline + sum of SHAP values − model output|; should be ~0.")
        st.dataframe(pd.DataFrame({
            "quantity": ["Output scale", "Baseline / expected value E[f(X)]", "Sum of SHAP values",
                         "Reconstructed output (baseline + sum)", "Model output f(x) = log(P / (1 − P))",
                         "Model output as P(yes)"],
            "value": ["log-odds of 'yes'", f"{shap_r['base_value']:+.4f}",
                      f"{shap_r['reconstructed'] - shap_r['base_value']:+.4f}", f"{shap_r['reconstructed']:+.6f}",
                      f"{shap_r['model_pred']:+.6f}", f"{p:.2%}"],
        }), hide_index=True, width="stretch")
        st.caption("SHAP values add up exactly to the model output, so the reconstruction error should be ~0 "
                   "(only floating-point noise).")

with tab_agr:
    st.header("Agreement between LIME and SHAP")
    st.caption(f"The month, the contact channel and the five economic indicators all describe *when* the call was "
               f"made and move together in the data, so LIME varies them together and the comparison counts them as "
               f"one factor, **{E.PERIOD_NAME}** (the sum of their weights).")
    a, b, c = st.columns(3)
    a.metric("Top-3 agreement", f"{agr['topk_agreement']:.2f}",
             help="|top-3 LIME ∩ top-3 SHAP| / 3, with the economic period as one factor")
    b.metric("Shared top-3 factors", f"{len(agr['shared'])} of 3")
    c.metric("Directional agreement (shared)",
             "n/a" if agr["directional_agreement"] is None else f"{agr['directional_agreement']:.2f}",
             help="Among shared top-3 factors, the share where LIME and SHAP have the same sign.")

    lw_p, sw_p = E.period_grouped(lime_r["weights"]), E.period_grouped(shap_r["values"])

    def sign(v):
        return "↑ raises" if v > 0 else ("↓ lowers" if v < 0 else "0")

    rows = []
    for rank in range(3):
        lf, sf = agr["lime_top"][rank], agr["shap_top"][rank]
        rows.append({"rank": rank + 1,
                     "LIME factor": lf,
                     "LIME weight": f"{lw_p[lf]:+.4f} ({sign(lw_p[lf])})",
                     "SHAP factor": sf, "SHAP value": f"{sw_p[sf]:+.4f} ({sign(sw_p[sf])})"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.plotly_chart(UC.comparison({"weights": lw_p}, {"values": sw_p}), config=UC.CONFIG, key="cmp_chart")
    st.caption(f"On all 19 separate features the top-3 agreement is {agr19['topk_agreement']:.2f}. It is lower "
               "because LIME cannot reliably split the credit *between* the seven period features (they move "
               "together), so their individual ranking can change from run to run. The methods also answer "
               "slightly different questions: LIME's weight measures the effect of the client's value falling in "
               "its quartile bin or category within a local linear fit, SHAP the contribution relative to the "
               "average background client.")

with tab_wi:
    st.header("What-if explorer")
    st.caption("Change one input and see how the model's predicted chance responds, with every other input kept "
               "as entered. This shows the model's behaviour, not cause and effect. The economic indicators move "
               "together in reality, so changing only one of them creates a combination that may never occur.")
    wf = st.selectbox("Input to vary", WHAT_IF_FEATURES, format_func=lambda f: C.FEATURE_LABELS[f], key="wi_feat")
    rng = meta["numeric_ranges"][wf]
    lo, hi = float(rng["min"]), float(rng["max"])
    cur = float(raw[wf])
    if wf in INTEGER_FEATURES:
        hi_i = int(min(hi, 30)) if wf == "campaign" else int(hi)
        grid = tuple(float(v) for v in range(int(lo), hi_i + 1))
        chosen = float(st.slider("What-if value", int(lo), hi_i, int(min(max(cur, lo), hi_i)), 1, key=f"wi_{wf}"))
    else:
        grid = tuple(np.round(np.linspace(lo, hi, 80), 4))
        step = round((hi - lo) / 100, 3) or 0.001
        chosen = float(st.slider("What-if value", lo, hi, float(min(max(cur, lo), hi)), step, key=f"wi_{wf}",
                                 format="%.3f"))
    probs = what_if_curve(raw_items, wf, grid, CODE_VERSION)
    p_chosen = float(what_if_curve(raw_items, wf, (chosen,), CODE_VERSION)[0])
    a, b, c = st.columns(3)
    a.metric("P(yes) as entered", f"{p:.1%}")
    b.metric("P(yes) at what-if value", f"{p_chosen:.1%}", delta=f"{(p_chosen - p) * 100:+.1f} pp")
    c.metric("Decision at what-if value", "YES" if p_chosen >= thr else "NO")
    st.plotly_chart(UC.what_if(wf, np.array(grid), probs, cur, chosen, p_chosen, thr), config=UC.CONFIG,
                    key="wi_chart")

with tab_lim:
    st.markdown(E.LIMITATIONS)
    st.subheader("Input used for this prediction")
    shown = pd.DataFrame({"feature": [C.FEATURE_LABELS[f] for f in C.FEATURES],
                          "value": [show_value(f, x.iloc[0][f]) for f in C.FEATURES]})
    st.dataframe(shown, hide_index=True, width="stretch")
