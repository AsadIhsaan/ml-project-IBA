"""Cleaning, train/test split and the preprocessing pipeline.

Only row-wise cleaning happens before the split. Scaling and one-hot encoding are
fitted inside each cross-validation fold, so the test data never leaks into training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as C

OTHER_NUMERIC = [c for c in C.NUMERIC_FEATURES if c != "pdays"]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Deterministic cleaning of the raw UCI file."""
    df = raw.copy()
    df.columns = [c.replace(".", "_") for c in df.columns]
    # Exact duplicates are data-entry copies and could otherwise land in both splits.
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.drop(columns=["duration"])
    df[C.TARGET] = (df[C.TARGET] == "yes").astype(int)
    for col in C.CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)
    for col in C.NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col])
    return df[C.FEATURES + [C.TARGET]]


def load_clean() -> pd.DataFrame:
    """Read the cleaned CSV produced by scripts/prepare_data.py."""
    dtypes = {c: str for c in C.CATEGORICAL_FEATURES}
    df = pd.read_csv(C.DATA_CLEAN, index_col=0, dtype=dtypes, keep_default_na=False)
    for col in C.NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col])
    df[C.TARGET] = df[C.TARGET].astype(int)
    return df


def split(df: pd.DataFrame):
    X, y = df[C.FEATURES], df[C.TARGET]
    return train_test_split(
        X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_STATE
    )


def _pdays_features(X):
    """Split pdays=999 ('never contacted') into a flag and a day count."""
    x = np.asarray(X, dtype=float).reshape(-1, 1)
    never = (x == C.PDAYS_NEVER).astype(float)
    days = np.where(never == 1, 0.0, x)
    return np.hstack([never, days])


def _pdays_names(transformer, input_features):
    return np.array(["pdays_never_contacted", "pdays_days"], dtype=object)


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Numeric passthrough/scaling, pdays split and one-hot encoding."""
    scale = StandardScaler() if scale_numeric else "passthrough"
    pdays = Pipeline([
        ("split", FunctionTransformer(_pdays_features, feature_names_out=_pdays_names)),
        ("scale", scale),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", scale, OTHER_NUMERIC),
            ("pdays", pdays, ["pdays"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             C.CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def transformed_to_original(preprocessor: ColumnTransformer) -> list[str]:
    """Map every transformed column back to its original input feature."""
    mapping: list[str] = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "remainder" or trans == "drop":
            continue
        if name == "num":
            mapping.extend(cols)
        elif name == "pdays":
            mapping.extend(["pdays", "pdays"])
        elif name == "cat":
            for col, cats in zip(cols, trans.categories_):
                mapping.extend([col] * len(cats))
        else:
            raise ValueError(f"unknown transformer: {name}")
    assert len(mapping) == len(preprocessor.get_feature_names_out())
    return mapping


def aggregation_matrix(preprocessor: ColumnTransformer) -> np.ndarray:
    """Matrix M so that SHAP values on model columns become original-feature values."""
    mapping = transformed_to_original(preprocessor)
    matrix = np.zeros((len(mapping), len(C.FEATURES)))
    for row, feature in enumerate(mapping):
        matrix[row, C.FEATURES.index(feature)] = 1.0
    return matrix
