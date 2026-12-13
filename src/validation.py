"""Validation of a single user-supplied observation before it reaches the model.

* errors   -> the input is invalid or logically impossible; no prediction is made.
* warnings -> the input is valid but outside what the model saw in training (extrapolation),
              so the prediction and explanations are less trustworthy.
"""
from __future__ import annotations

import math

from . import config as C

# Hard limits: physically/logically plausible values. Wider than the training range on purpose.
HARD_LIMITS = {
    "age": (17, 100),
    "campaign": (1, 60),
    "pdays": (0, 999),
    "previous": (0, 10),
    "emp_var_rate": (-5.0, 5.0),
    "cons_price_idx": (90.0, 96.0),
    "cons_conf_idx": (-60.0, -20.0),
    "euribor3m": (0.0, 6.0),
    "nr_employed": (4800.0, 5400.0),
}
INTEGER_FEATURES = {"age", "campaign", "pdays", "previous"}
MAX_REAL_PDAYS = 27  # largest non-sentinel value in the training data


def validate(inp: dict, metadata: dict) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    cats = metadata["categories"]
    ranges = metadata["numeric_ranges"]

    missing = [f for f in C.FEATURES if f not in inp or inp[f] is None or inp[f] == ""]
    if missing:
        errors.append(f"Missing value(s) for: {', '.join(missing)}.")
        return errors, warnings

    for f in C.CATEGORICAL_FEATURES:
        if str(inp[f]) not in cats[f]:
            errors.append(f"'{inp[f]}' is not a valid value for {C.FEATURE_LABELS[f]}. Allowed: {', '.join(cats[f])}.")

    for f in C.NUMERIC_FEATURES:
        v = inp[f]
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"{C.FEATURE_LABELS[f]} must be a number.")
            continue
        if math.isnan(v) or math.isinf(v):
            errors.append(f"{C.FEATURE_LABELS[f]} must be a finite number.")
            continue
        lo, hi = HARD_LIMITS[f]
        if not lo <= v <= hi:
            errors.append(f"{C.FEATURE_LABELS[f]} = {v:g} is outside the allowed range [{lo:g}, {hi:g}].")
            continue
        if f in INTEGER_FEATURES and v != int(v):
            errors.append(f"{C.FEATURE_LABELS[f]} must be a whole number.")
            continue
        r = ranges[f]
        if not r["min"] <= v <= r["max"]:
            warnings.append(f"{C.FEATURE_LABELS[f]} = {v:g} is outside the training range "
                            f"[{r['min']:g}, {r['max']:g}]; the model is extrapolating.")

    if errors:
        return errors, warnings

    # Logical consistency rules that hold in every row of the dataset
    prev, pout, pdays = int(inp["previous"]), str(inp["poutcome"]), int(inp["pdays"])
    if prev == 0 and pout != "nonexistent":
        errors.append("If the client was never contacted before (previous = 0), the previous outcome must be "
                      "'No previous campaign' (nonexistent).")
    if prev > 0 and pout == "nonexistent":
        errors.append("If the client was contacted before (previous > 0), the previous outcome cannot be "
                      "'No previous campaign' (nonexistent); choose 'Failure' or 'Success'.")
    if pdays != C.PDAYS_NEVER and prev == 0:
        errors.append("Days since previous contact is set, but previous contacts = 0. Use 999 for 'never contacted' "
                      "or increase the number of previous contacts.")
    if pout == "success" and pdays == C.PDAYS_NEVER:
        warnings.append("Previous outcome is 'success' but days since previous contact is 999; every 'success' in "
                        "the training data has a recorded number of days.")
    if MAX_REAL_PDAYS < pdays < C.PDAYS_NEVER:
        warnings.append(f"Days since previous contact = {pdays}; the training data only contains 0–{MAX_REAL_PDAYS} "
                        "or 999, so the model is extrapolating.")
    if str(inp["default"]) == "yes":
        warnings.append("Only 3 training clients had 'credit in default = yes', so the model knows little about this case.")
    return errors, warnings
