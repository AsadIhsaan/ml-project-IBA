"""LIME + SHAP explanation pipeline shared by the evaluation notebook and the Streamlit app.

Design decisions
----------------
* Both methods explain the SAME model output: the **log-odds** of class 1 ("client subscribes"),
  f(x) = log(P / (1 - P)), which is the raw output of a boosted-tree classifier (course notes Ch20:
  "For a boosted classifier the units are log-odds, not probabilities").
    - LIME: regression mode, its prediction function returns the log-odds of P(y=1 | x), so the
      surrogate's weights are changes in log-odds.
    - SHAP: TreeExplainer(model_output="raw", feature_perturbation="interventional") with a
      background sample from the training set -> phi sums to f(x) - E[f(X)] in log-odds.
  The app turns the final log-odds back into a probability for the user.
* Both methods are expressed on the 19 ORIGINAL input features.
    - LIME perturbs the original features directly (categoricals as integer codes).
    - SHAP is computed on the one-hot/derived model columns and then summed back to the
      original feature each column came from (exact, because SHAP values are additive).
* Nothing here trains the predictive model; explainers are built once offline and loaded.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

import cloudpickle
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from . import config as C
from .features import aggregation_matrix

CAT_IDX = [C.FEATURES.index(c) for c in C.CATEGORICAL_FEATURES]
LIME_NUM_SAMPLES = 5000
SHAP_BACKGROUND_SIZE = 200
OUTPUT_SCALE = "log-odds"
_EPS = 1e-12


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


# --------------------------------------------------------------------------- encoding
def encode_for_lime(df: pd.DataFrame, categories: dict[str, list[str]]) -> np.ndarray:
    """Original features -> float matrix (categoricals become integer codes)."""
    out = np.zeros((len(df), len(C.FEATURES)), dtype=float)
    for j, col in enumerate(C.FEATURES):
        if col in categories:
            lookup = {v: i for i, v in enumerate(categories[col])}
            out[:, j] = df[col].astype(str).map(lookup).astype(float).values
        else:
            out[:, j] = df[col].astype(float).values
    if np.isnan(out).any():
        raise ValueError("Unknown category encountered while encoding for LIME")
    return out


def decode_from_lime(arr: np.ndarray, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Float matrix (possibly perturbed by LIME) -> original-feature DataFrame for the pipeline."""
    arr = np.atleast_2d(arr)
    data = {}
    for j, col in enumerate(C.FEATURES):
        if col in categories:
            cats = categories[col]
            idx = np.clip(np.rint(arr[:, j]).astype(int), 0, len(cats) - 1)
            data[col] = np.asarray(cats, dtype=object)[idx]
        else:
            data[col] = arr[:, j]
    return pd.DataFrame(data, columns=C.FEATURES)


# --------------------------------------------------------------------------- building
def build_lime_explainer(train_encoded: np.ndarray, categories: dict[str, list[str]],
                         seed: int = C.RANDOM_STATE) -> LimeTabularExplainer:
    return LimeTabularExplainer(
        training_data=train_encoded,
        mode="regression",          # the explained output is the log-odds of P(yes)
        feature_names=C.FEATURES,
        categorical_features=CAT_IDX,
        categorical_names={j: categories[C.FEATURES[j]] for j in CAT_IDX},
        discretize_continuous=True,
        discretizer="quartile",
        random_state=seed,
    )


def build_shap_explainer(pipeline, background_transformed: np.ndarray) -> shap.TreeExplainer:
    masker = shap.maskers.Independent(background_transformed,
                                      max_samples=len(background_transformed))
    return shap.TreeExplainer(
        pipeline[-1],
        data=masker,
        feature_perturbation="interventional",
        model_output="raw",         # log-odds for LightGBM / XGBoost
    )


# --------------------------------------------------------------------------- bundle
@dataclass
class XAIBundle:
    pipeline: object
    metadata: dict
    lime_explainer: LimeTabularExplainer
    shap_explainer: shap.TreeExplainer
    agg_matrix: np.ndarray = field(repr=False)

    @property
    def categories(self) -> dict[str, list[str]]:
        return self.metadata["categories"]

    @property
    def threshold(self) -> float:
        return float(self.metadata["threshold"])

    def predict_proba_df(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(df[C.FEATURES])[:, 1]

    def log_odds_df(self, df: pd.DataFrame) -> np.ndarray:
        return logit(self.predict_proba_df(df))

    def lime_predict_fn(self, arr: np.ndarray) -> np.ndarray:
        """LIME's black-box function: log-odds of P(yes) for each perturbed row (1-D)."""
        return logit(self.pipeline.predict_proba(decode_from_lime(arr, self.categories))[:, 1])


def save_bundle(pipeline, metadata: dict, train_encoded: np.ndarray,
                background_transformed: np.ndarray, out_dir: Path = C.ARTIFACTS) -> None:
    """Persist model + explainer artifacts used for inference."""
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_dir / "model.joblib")
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    # Raw inputs needed to rebuild the explainers (used only as a fallback)
    np.savez_compressed(out_dir / "explainer_background.npz",
                        lime_train_encoded=train_encoded,
                        shap_background=background_transformed)
    lime_exp = build_lime_explainer(train_encoded, metadata["categories"])
    shap_exp = build_shap_explainer(pipeline, background_transformed)
    with open(out_dir / "lime_explainer.pkl", "wb") as f:
        cloudpickle.dump(lime_exp, f)
    with open(out_dir / "shap_explainer.pkl", "wb") as f:
        cloudpickle.dump(shap_exp, f)


def load_bundle(art_dir: Path = C.ARTIFACTS) -> XAIBundle:
    """Load saved artifacts. Never retrains the model."""
    pipeline = joblib.load(art_dir / "model.joblib")
    metadata = json.loads((art_dir / "metadata.json").read_text())
    try:
        with open(art_dir / "lime_explainer.pkl", "rb") as f:
            lime_exp = cloudpickle.load(f)
        with open(art_dir / "shap_explainer.pkl", "rb") as f:
            shap_exp = cloudpickle.load(f)
        metadata["_explainer_source"] = "pickled explainers"
    except Exception as e:  # e.g. Python/library version mismatch on the host
        bg = np.load(art_dir / "explainer_background.npz")
        lime_exp = build_lime_explainer(bg["lime_train_encoded"], metadata["categories"])
        shap_exp = build_shap_explainer(pipeline, bg["shap_background"])
        metadata["_explainer_source"] = f"rebuilt from saved background data ({type(e).__name__})"
    return XAIBundle(pipeline, metadata, lime_exp, shap_exp, aggregation_matrix(pipeline[0]))


# --------------------------------------------------------------------------- explaining
def seeded_lime(explainer: LimeTabularExplainer, seed: int) -> LimeTabularExplainer:
    """Copy of the saved LIME explainer whose sampling is fully determined by `seed`.

    The saved explainer holds a RandomState that advances on every call (shared with its
    discretizer, which samples values inside quartile bins). Copying and re-seeding makes
    each explanation reproducible and independent of earlier requests.
    """
    exp = copy.deepcopy(explainer)
    rs = np.random.RandomState(seed)
    exp.random_state = rs
    if getattr(exp, "discretizer", None) is not None:
        exp.discretizer.random_state = rs
    return exp


def explain_lime(bundle: XAIBundle, x: pd.DataFrame, seed: int = C.RANDOM_STATE,
                 num_samples: int = LIME_NUM_SAMPLES) -> dict:
    """LIME explanation of the log-odds of P(y=1) for one observation, using all 19 features."""
    explainer = seeded_lime(bundle.lime_explainer, seed)
    row = encode_for_lime(x[C.FEATURES], bundle.categories)[0]
    exp = explainer.explain_instance(
        row, bundle.lime_predict_fn,
        num_features=len(C.FEATURES), num_samples=num_samples,
    )
    weights = {C.FEATURES[i]: float(w) for i, w in exp.as_map()[1]}
    conditions = {C.FEATURES[i]: lab for (i, _), (lab, _) in zip(exp.as_map()[1], exp.as_list())}
    return {
        "weights": weights,                          # original feature -> weight (log-odds)
        "conditions": conditions,                    # e.g. "euribor3m <= 1.34"
        "fidelity_r2": float(exp.score),             # weighted R^2 of the local surrogate
        "surrogate_pred": float(np.ravel(exp.local_pred)[0]),   # log-odds
        "model_pred": float(exp.predicted_value),               # log-odds
        "intercept": float(exp.intercept[1]),
        "scale": OUTPUT_SCALE,
    }


def _positive_class(values, expected):
    vals = values if not isinstance(values, list) else values[1]
    vals = np.asarray(vals)
    if vals.ndim == 3:
        vals = vals[..., 1]
    ev = np.ravel(np.asarray(expected, dtype=float))
    ev = float(ev[1] if ev.size == 2 else ev[0])
    return vals, ev


def explain_shap(bundle: XAIBundle, x: pd.DataFrame) -> dict:
    """SHAP values on the log-odds scale, aggregated to the original features."""
    Xt = bundle.pipeline[0].transform(x[C.FEATURES])
    raw_vals = bundle.shap_explainer.shap_values(Xt)
    vals, base = _positive_class(raw_vals, bundle.shap_explainer.expected_value)
    phi_t = np.asarray(vals)[0]
    phi = phi_t @ bundle.agg_matrix
    model_pred = float(bundle.log_odds_df(x)[0])        # f(x) in log-odds
    recon = base + float(phi.sum())
    return {
        "values": {f: float(v) for f, v in zip(C.FEATURES, phi)},
        "base_value": base,
        "reconstructed": recon,
        "model_pred": model_pred,
        "abs_error": abs(recon - model_pred),
        "scale": OUTPUT_SCALE,
    }


def top_k(weights: dict[str, float], k: int = 3) -> list[str]:
    return [f for f, _ in sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]]


def agreement(lime_w: dict[str, float], shap_w: dict[str, float], k: int = 3) -> dict:
    """Top-k feature agreement (|shared|/k) and sign agreement among shared features."""
    tl, ts = top_k(lime_w, k), top_k(shap_w, k)
    shared = [f for f in tl if f in ts]
    same_sign = [f for f in shared if np.sign(lime_w[f]) == np.sign(shap_w[f])]
    return {
        "lime_top": tl,
        "shap_top": ts,
        "shared": shared,
        "topk_agreement": len(shared) / k,
        "directional_agreement": (len(same_sign) / len(shared)) if shared else None,
        "same_direction": same_sign,
    }


def explain_all(bundle: XAIBundle, x: pd.DataFrame, seed: int = C.RANDOM_STATE) -> dict:
    lime_res = explain_lime(bundle, x, seed=seed)
    shap_res = explain_shap(bundle, x)
    prob = float(bundle.predict_proba_df(x)[0])
    return {
        "prob_yes": prob,
        "threshold": bundle.threshold,
        "pred_label": int(prob >= bundle.threshold),
        "lime": lime_res,
        "shap": shap_res,
        "agreement": agreement(lime_res["weights"], shap_res["values"]),
    }


# --------------------------------------------------------------------------- plots
POS, NEG = "#ff0051", "#008bfb"  # same colours as shap's waterfall: red raises, blue lowers the log-odds


def _fmt_value(feature, value):
    if feature == "pdays" and float(value) == C.PDAYS_NEVER:
        return "999 (none)"
    if isinstance(value, (float, np.floating)):
        return f"{value:g}"
    return str(value)


def plot_lime(lime_res: dict, top: int = 10):
    items = sorted(lime_res["weights"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:top][::-1]
    labels = [lime_res["conditions"][f] for f, _ in items]
    vals = [w for _, w in items]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(items) + 1.2))
    ax.barh(labels, vals, color=[POS if v > 0 else NEG for v in vals])
    ax.axvline(0, color="#555", lw=0.8)
    ax.set_xlabel("LIME weight (change in log-odds of yes)")
    ax.set_title("LIME: local surrogate weights (top features)")
    fig.tight_layout()
    return fig


def plot_shap_waterfall(shap_res: dict, x: pd.DataFrame, top: int = 10):
    feats = C.FEATURES
    vals = np.array([shap_res["values"][f] for f in feats])
    display = [_fmt_value(f, x.iloc[0][f]) for f in feats]
    expl = shap.Explanation(values=vals, base_values=shap_res["base_value"],
                            data=np.array(display, dtype=object), feature_names=feats)
    plt.figure()
    shap.plots.waterfall(expl, max_display=top, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 0.45 * top + 1.8)
    fig.suptitle("SHAP: contributions to the log-odds of yes", fontsize=11)
    fig.tight_layout()
    return fig


def plot_comparison(lime_res: dict, shap_res: dict, top: int = 8):
    """Side-by-side normalised importance (signed) for LIME vs SHAP."""
    lw, sw = lime_res["weights"], shap_res["values"]
    feats = list(dict.fromkeys(top_k(lw, top) + top_k(sw, top)))
    feats = sorted(feats, key=lambda f: abs(sw[f]) + abs(lw[f]))[-top:]
    # normalise by the total |importance| over ALL 19 features within each method
    lime_tot = sum(abs(v) for v in lw.values()) or 1.0
    shap_tot = sum(abs(v) for v in sw.values()) or 1.0
    lime_n = np.array([lw[f] for f in feats]) / lime_tot
    shap_n = np.array([sw[f] for f in feats]) / shap_tot
    y = np.arange(len(feats))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(feats) + 1.2))
    # colours identify the METHOD here (not the direction), so neutral tones are used
    ax.barh(y + 0.2, lime_n, height=0.4, label="LIME", color="#9aa5b1")
    ax.barh(y - 0.2, shap_n, height=0.4, label="SHAP", color="#1f4e79")
    ax.set_yticks(y, feats)
    ax.axvline(0, color="#555", lw=0.8)
    ax.set_xlabel("Signed share of total |importance| within each method")
    ax.set_title("LIME vs SHAP on the same features")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- plain language
def fidelity_band(r2: float) -> str:
    """LIME fidelity bands from the course notes (Ch19): >0.9 excellent, 0.7-0.9 good,
    0.5-0.7 moderate, below 0.5 poor. "Never trust an explanation with R^2 < 0.7"."""
    return ("excellent" if r2 > 0.9 else "good" if r2 >= 0.7 else "moderate" if r2 >= 0.5 else "poor")


def plain_language(result: dict, x: pd.DataFrame) -> str:
    prob = result["prob_yes"]
    thr_note = "likely" if result["pred_label"] == 1 else "unlikely"
    s = result["shap"]["values"]
    up = [f for f in top_k(s, 5) if s[f] > 0][:3]
    down = [f for f in top_k(s, 5) if s[f] < 0][:3]

    def describe(fs):
        return ", ".join(f"**{C.SHORT_LABELS[f]}** ({_fmt_value(f, x.iloc[0][f])})" for f in fs)

    base_prob = float(sigmoid(result["shap"]["base_value"]))
    lines = [
        f"The model estimates a **{prob:.0%} chance** that this client subscribes to a term deposit, "
        f"so it treats the client as **{thr_note}** to subscribe "
        f"(the decision cut-off is {result_threshold(result):.0%}). A client with the average model score "
        f"in the reference data would get about {base_prob:.0%}.",
    ]
    if up:
        lines.append(f"- Factors that **raised** the chance for this client: {describe(up)}.")
    if down:
        lines.append(f"- Factors that **lowered** the chance: {describe(down)}.")
    agr = result["agreement"]
    fid = result["lime"]["fidelity_r2"]
    band = fidelity_band(fid)
    lines.append(
        f"- The two explanation methods share {len(agr['shared'])} of their top-3 factors"
        + (f" and agree on the direction for {len(agr['same_direction'])} of them." if agr["shared"] else ".")
        + f" LIME's simplified model fits the model around this client with R² = {fid:.2f} ({band})."
    )
    if fid < 0.7:
        lines.append("- LIME's R² is below 0.7, the level the course notes set for trusting a LIME explanation, so "
                     "treat the LIME chart as a rough indication only and rely mainly on the **SHAP** chart: for "
                     "this type of model its contributions are computed exactly and add up to the model's output.")
    elif agr["topk_agreement"] < 2 / 3:
        lines.append("- The two methods disagree on the main factors here, so neither ranking should be "
                     "trusted on its own. SHAP's contributions add up exactly to the model's output.")
    return "\n".join(lines)


def result_threshold(result: dict) -> float:
    return result.get("threshold", 0.5)


LIMITATIONS = """
**Limitations of these explanations**
- They describe how *the model* reacts to this client's data. They do not show what *causes* a client to subscribe.
  Changing a factor in real life will not necessarily change the outcome.
- Several economic indicators (Euribor rate, employment rate, number of employees) move together. When inputs
  are this correlated, credit can be shared out among them somewhat arbitrarily, so the exact ranking of these
  features is less reliable than their combined effect.
- Both charts measure contributions in **log-odds** (the model's internal score), not in percentage points.
  A contribution of +0.5 raises the odds of subscribing by a factor of about 1.65; how many percentage points
  that adds depends on the client's other values, so the contributions cannot simply be read as percentages.
- LIME fits a simple model to random variations of this client. Its weights change slightly with the
  random seed, and when its fidelity (R²) is below 0.7 it is not a faithful summary of the model.
- LIME only sees which quartile range a number falls in (e.g. "Euribor ≤ 1.34"), not its exact value, so it
  describes broad trends across those ranges rather than this exact client. Its simplified prediction can
  therefore differ noticeably from the model's actual output (both are shown under the diagnostics).
- SHAP values are measured against a reference group of 200 training clients. A different reference group
  would shift the baseline and the contributions.
- The model learned from 2008–2010 Portuguese campaign data and may not transfer to other banks, countries or periods.
"""
