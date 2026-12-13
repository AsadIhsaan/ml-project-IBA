"""Group-outcome (fairness) audit of the deployed model on the held-out test set.

Bank Marketing has no sex or ethnicity column. The two personal attributes it does hold,
age and marital status, are the ones a regulator would ask about, and both are model
inputs. This script checks, for groups defined by them:

  * whether the model ranks clients equally well in each group (ROC-AUC),
  * whether it flags clients at similar rates (predicted-positive rate) and makes similar
    errors (true-positive rate = recall, false-positive rate) at the deployed threshold,
  * how much of the model's explanation (mean |SHAP|, log-odds) goes to age and marital.

It loads the saved artifacts and reuses the exact train/test split. Nothing is retrained.
Run from the repo root:  python scripts/fairness_audit.py
Writes experiments/fairness_audit_groups.csv, experiments/fairness_audit_shap_share.csv,
experiments/fairness_audit.json and reports/figures/fairness_audit.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.data import load_clean, split  # noqa: E402
from src.explain import _positive_class, load_bundle  # noqa: E402

AGE_BINS = [0, 29, 59, 200]
AGE_LABELS = ["under 30", "30-59", "60 and over"]
SHAP_SAMPLE = 2000  # test rows used for the SHAP share (all rows are used for the group metrics)


def group_metrics(name: str, groups: pd.Series, y: np.ndarray, p: np.ndarray, thr: float) -> list[dict]:
    yhat = (p >= thr).astype(int)
    rows = []
    for g in groups.cat.categories if hasattr(groups, "cat") else sorted(groups.unique()):
        m = (groups == g).to_numpy()
        yt, yp, pp = y[m], yhat[m], p[m]
        rows.append({
            "attribute": name,
            "group": str(g),
            "n": int(m.sum()),
            "actual_yes_rate": float(yt.mean()),
            "mean_predicted_prob": float(pp.mean()),
            "predicted_positive_rate": float(yp.mean()),
            "true_positive_rate": float(yp[yt == 1].mean()) if (yt == 1).any() else np.nan,
            "false_positive_rate": float(yp[yt == 0].mean()) if (yt == 0).any() else np.nan,
            "precision": float(yt[yp == 1].mean()) if (yp == 1).any() else np.nan,
            "roc_auc": float(roc_auc_score(yt, pp)) if 0 < yt.sum() < len(yt) else np.nan,
        })
    return rows


def main() -> None:
    bundle = load_bundle()
    thr = bundle.threshold
    _, X_test, _, y_test = split(load_clean())
    y = y_test.to_numpy()
    p = bundle.predict_proba_df(X_test)

    age_group = pd.cut(X_test["age"], bins=AGE_BINS, labels=AGE_LABELS)
    marital = X_test["marital"].astype(str)
    rows = group_metrics("age group", age_group, y, p, thr) + group_metrics("marital status", marital, y, p, thr)
    overall = group_metrics("all", pd.Series(["all test clients"] * len(y), index=X_test.index), y, p, thr)
    groups = pd.DataFrame(overall + rows)
    C.EXPERIMENTS.mkdir(exist_ok=True)
    groups.round(4).to_csv(C.EXPERIMENTS / "fairness_audit_groups.csv", index=False)

    # share of the explanation that goes to each feature (mean |SHAP| on log-odds)
    sample = X_test.sample(n=min(SHAP_SAMPLE, len(X_test)), random_state=C.RANDOM_STATE)
    Xt = bundle.pipeline[0].transform(sample[C.FEATURES])
    vals, _ = _positive_class(bundle.shap_explainer.shap_values(Xt), bundle.shap_explainer.expected_value)
    phi = np.asarray(vals) @ bundle.agg_matrix
    mean_abs = pd.Series(np.abs(phi).mean(axis=0), index=C.FEATURES).sort_values(ascending=False)
    share = pd.DataFrame({"mean_abs_shap_log_odds": mean_abs, "share_of_total": mean_abs / mean_abs.sum()})
    share["rank"] = np.arange(1, len(share) + 1)
    share.round(4).to_csv(C.EXPERIMENTS / "fairness_audit_shap_share.csv", index_label="feature")

    # gaps between groups, per attribute (max minus min across groups with n >= 100)
    gaps = {}
    for attr in ["age group", "marital status"]:
        g = groups[(groups.attribute == attr) & (groups.n >= 100)]
        gaps[attr] = {k: float(g[k].max() - g[k].min())
                      for k in ["actual_yes_rate", "predicted_positive_rate", "true_positive_rate",
                                "false_positive_rate", "roc_auc"]}
    record = {
        "threshold": thr,
        "n_test": int(len(y)),
        "shap_sample": int(len(sample)),
        "age_bins": AGE_LABELS,
        "gaps_max_minus_min_groups_n_ge_100": gaps,
        "shap_share": {f: {"rank": int(share.loc[f, "rank"]), "share": float(share.loc[f, "share_of_total"])}
                       for f in ["age", "marital"]},
        "note": "Groups with fewer than 100 test clients (marital = unknown) are listed but left out of the gaps.",
    }
    (C.EXPERIMENTS / "fairness_audit.json").write_text(json.dumps(record, indent=2))

    # figure: actual vs predicted-positive rate, and TPR / FPR, per group
    plot = groups[(groups.attribute != "all") & (groups.n >= 100)].reset_index(drop=True)
    labels = [f"{r.group}\n(n={r.n})" for r in plot.itertuples()]
    xpos = np.arange(len(plot))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    w = 0.38
    axes[0].bar(xpos - w / 2, plot.actual_yes_rate, w, label="actual subscribe rate", color="#4C78A8")
    axes[0].bar(xpos + w / 2, plot.predicted_positive_rate, w, label="flagged by model", color="#F58518")
    axes[0].set_title("How often each group subscribes vs is flagged")
    axes[1].bar(xpos - w / 2, plot.true_positive_rate, w, label="recall (TPR)", color="#54A24B")
    axes[1].bar(xpos + w / 2, plot.false_positive_rate, w, label="false-positive rate", color="#E45756")
    axes[1].set_title(f"Errors at the deployed threshold ({thr:.3f})")
    n_age = int((plot.attribute == "age group").sum())
    for ax in axes:
        ax.set_xticks(xpos, labels, fontsize=8)
        ax.axvline(n_age - 0.5, color="grey", lw=0.8, ls="--")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Fairness audit on the held-out test set: age groups (left of line) and marital status (right)",
                 fontsize=10)
    fig.tight_layout()
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / "fairness_audit.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(groups.round(3).to_string(index=False))
    print()
    print(share.head(8).round(4).to_string())
    print()
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
