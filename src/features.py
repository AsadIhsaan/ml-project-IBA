"""Preprocessing pipeline and the mapping from transformed columns back to original features."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as C

OTHER_NUMERIC = [c for c in C.NUMERIC_FEATURES if c != "pdays"]


def pdays_features(X):
    """Split the 'pdays' sentinel into (never_contacted flag, days_since_contact).

    pdays == 999 means 'never contacted'; treating 999 as a real number of days would
    distort the linear baseline. Days are set to 0 when the flag is on.
    """
    x = np.asarray(X, dtype=float).reshape(-1, 1)
    never = (x == C.PDAYS_NEVER).astype(float)
    days = np.where(never == 1, 0.0, x)
    return np.hstack([never, days])


def pdays_feature_names(transformer, input_features):
    return np.array(["pdays_never_contacted", "pdays_days"], dtype=object)


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """scale_numeric=True for the linear baseline / MLP; trees do not need scaling."""
    def num_step():
        return StandardScaler() if scale_numeric else "passthrough"

    pdays_pipe = Pipeline([
        ("split", FunctionTransformer(pdays_features, feature_names_out=pdays_feature_names)),
        ("scale", num_step()),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_step(), OTHER_NUMERIC),
            ("pdays", pdays_pipe, ["pdays"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), C.CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def transformed_to_original(fitted_ct: ColumnTransformer) -> list[str]:
    """For every output column of the fitted ColumnTransformer, the original feature it came from.

    Used to sum SHAP values of one-hot / derived columns back onto the 19 original
    input features, so LIME and SHAP are compared on the same feature set.
    """
    mapping: list[str] = []
    for name, trans, cols in fitted_ct.transformers_:
        if name == "remainder" or trans == "drop":
            continue
        if name == "num":
            mapping.extend(cols)
        elif name == "pdays":
            mapping.extend(["pdays", "pdays"])
        elif name == "cat":
            for col, cats in zip(cols, trans.categories_):
                mapping.extend([col] * len(cats))
        else:  # pragma: no cover
            raise ValueError(f"Unknown transformer {name}")
    n_out = len(fitted_ct.get_feature_names_out())
    assert len(mapping) == n_out, (len(mapping), n_out)
    return mapping


def aggregation_matrix(fitted_ct: ColumnTransformer) -> np.ndarray:
    """(n_transformed x n_original) 0/1 matrix M so that phi_original = phi_transformed @ M."""
    mapping = transformed_to_original(fitted_ct)
    M = np.zeros((len(mapping), len(C.FEATURES)))
    for i, orig in enumerate(mapping):
        M[i, C.FEATURES.index(orig)] = 1.0
    return M
