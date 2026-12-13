"""Loading, cleaning and splitting the UCI Bank Marketing (bank-additional-full) data."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def load_raw(path=C.DATA_RAW) -> pd.DataFrame:
    """Read the raw semicolon-separated file exactly as distributed by UCI."""
    return pd.read_csv(path, sep=";")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, row-wise cleaning that uses no statistics of the data.

    Because nothing here is *learned* from the data, applying it before the
    train/test split cannot leak information. All learned preprocessing
    (scaling, encoding) lives inside the sklearn Pipeline and is fit on
    training folds only.
    """
    df = df.copy()
    df.columns = [c.replace(".", "_") for c in df.columns]
    # exact duplicate records in the ORIGINAL file (all 21 columns identical, incl.
    # call duration) are data-entry duplicates. Done before dropping 'duration' so that
    # genuinely different calls that merely share feature values are kept.
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.drop(columns=C.LEAKY_COLUMNS)
    df[C.TARGET] = (df[C.TARGET] == "yes").astype(int)
    for col in C.CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)
    for col in C.NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col])
    return df[C.FEATURES + [C.TARGET]]


def load_clean() -> pd.DataFrame:
    return clean(load_raw())


def load_processed(path=C.DATA_CLEAN) -> pd.DataFrame:
    """Read the cleaned file exported by notebook 00 and restore the column types.

    The file keeps the cleaned row order and index, so `split()` on it gives exactly
    the same train/test rows as `split(load_clean())`.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run notebooks/00_data_cleaning.ipynb first")
    dtypes = {c: str for c in C.CATEGORICAL_FEATURES}
    df = pd.read_csv(path, index_col=0, dtype=dtypes, keep_default_na=False)
    expected = C.FEATURES + [C.TARGET]
    if list(df.columns) != expected:
        raise ValueError(f"unexpected columns in {path.name}: {list(df.columns)}")
    for col in C.NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col])
    df[C.TARGET] = df[C.TARGET].astype(int)
    return df


def split(df: pd.DataFrame):
    """Stratified hold-out split. The test set is used once, for final reporting."""
    X = df[C.FEATURES]
    y = df[C.TARGET]
    return train_test_split(
        X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_STATE
    )
