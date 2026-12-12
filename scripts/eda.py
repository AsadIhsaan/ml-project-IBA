"""Basic EDA: shapes, missing/unknown values, correlations and class balance.

Run:
    python scripts/eda.py
"""
from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.prep import load_clean  # noqa: E402


def main() -> None:
    df = load_clean()
    C.EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    C.FIGURES.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unknown": (df == "unknown").sum(),
        "distinct": df.nunique(),
    })
    summary.to_csv(C.EXPERIMENTS / "eda_summary.csv")

    numeric = df[C.NUMERIC_FEATURES].describe().T
    numeric.to_csv(C.EXPERIMENTS / "eda_numeric.csv")
    corr = df[C.NUMERIC_FEATURES].corr(method="spearman")
    corr.to_csv(C.EXPERIMENTS / "eda_correlations.csv")

    rates = {}
    for col in C.CATEGORICAL_FEATURES:
        rates[col] = df.groupby(
            col)[C.TARGET].mean().sort_values(ascending=False)
    pd.DataFrame(rates).to_csv(C.EXPERIMENTS / "eda_target_by_category.csv")

    print(f"rows={len(df)} features={len(C.FEATURES)} "
          f"positive={df[C.TARGET].mean():.2%}")
    print("strongest correlations:")
    pairs = corr.where(~(corr == 1)).stack().sort_values(ascending=False)
    print(pairs.head(4).to_string())

    fig, ax = plt.subplots(figsize=(4, 3))
    df[C.TARGET].value_counts().sort_index().plot.bar(
        ax=ax, color=["#64748b", "#2563eb"])
    ax.set_xticklabels(["no", "yes"], rotation=0)
    ax.set_title("Subscription rate")
    ax.set_ylabel("clients")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "eda_target.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(10, 8))
    for ax, col in zip(axes.ravel(), C.NUMERIC_FEATURES):
        df[col].plot.hist(ax=ax, bins=30, color="#2563eb", alpha=0.8)
        ax.set_title(col, fontsize=9)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "eda_numeric.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Spearman correlation (numeric features)")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "eda_correlation.png", dpi=130)
    plt.close(fig)

    chosen = ["poutcome", "month", "contact", "job"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    for ax, col in zip(axes, chosen):
        rates[col].plot.bar(ax=ax, color="#2563eb")
        ax.axhline(df[C.TARGET].mean(), color="black", ls="--", lw=1)
        ax.set_title(col, fontsize=9)
        ax.tick_params(axis="x", labelsize=7, rotation=45)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "eda_categorical.png", dpi=130)
    plt.close(fig)
    print("wrote EDA tables and figures")


if __name__ == "__main__":
    main()
