"""Data preparation steps from notebook 02, as reusable functions.

The functions are the ones defined in notebook 02, in the same order. The
only learned value, the income cap, is read from
configs/preparation_params.json, so new data is prepared with the values
fitted on the training set.
"""

import numpy as np

HOUSING_SUFFIXES = ("_AVG", "_MODE", "_MEDI")
EXT_SOURCE_COLS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


def clean_days_employed(frame):
    """Replace the DAYS_EMPLOYED sentinel with NaN and add an anomaly flag.
    Deterministic, no values learned from data, so it applies identically
    to train and test."""
    frame = frame.copy()
    sentinel = 365243
    frame["DAYS_EMPLOYED_ANOMALY"] = (frame["DAYS_EMPLOYED"] == sentinel).astype(int)
    frame["DAYS_EMPLOYED"] = frame["DAYS_EMPLOYED"].replace(sentinel, np.nan)
    return frame


def convert_days_to_years(frame):
    """Convert DAYS_* columns (negative days before application) to years.
    Deterministic. Excludes the DAYS_EMPLOYED_ANOMALY flag, which is a
    binary indicator, not a days measurement."""
    frame = frame.copy()
    days_cols = [
        c for c in frame.columns
        if c.startswith("DAYS_") and c != "DAYS_EMPLOYED_ANOMALY"
    ]
    for col in days_cols:
        years_col = col.replace("DAYS_", "YEARS_")
        frame[years_col] = -frame[col] / 365
    return frame, days_cols


def clean_code_gender(frame):
    """Map the invalid CODE_GENDER code 'XNA' to NaN. Deterministic.
    CODE_GENDER is excluded from modelling and kept only for fairness
    evaluation in the validation notebook."""
    frame = frame.copy()
    frame["CODE_GENDER"] = frame["CODE_GENDER"].replace("XNA", np.nan)
    return frame


def cap_income(frame, cap):
    frame = frame.copy()
    frame["AMT_INCOME_TOTAL"] = frame["AMT_INCOME_TOTAL"].clip(upper=cap)
    return frame


def add_missingness_features(frame):
    """Add row-level missingness summaries. Deterministic: counting missing
    values learns nothing from the data, so it applies to train and test
    identically. Individual columns keep their NaN values (no imputation)."""
    frame = frame.copy()
    housing_cols = [c for c in frame.columns if c.endswith(HOUSING_SUFFIXES)]
    frame["HOUSING_MISSING_SHARE"] = frame[housing_cols].isnull().mean(axis=1)
    frame["EXT_SOURCE_MISSING_COUNT"] = frame[EXT_SOURCE_COLS].isnull().sum(axis=1)
    return frame, housing_cols


def safe_divide(numerator, denominator):
    return numerator / denominator.replace(0, np.nan)


def add_ratio_features(frame):
    frame = frame.copy()
    frame["CREDIT_INCOME_RATIO"] = safe_divide(frame["AMT_CREDIT"], frame["AMT_INCOME_TOTAL"])
    frame["ANNUITY_INCOME_RATIO"] = safe_divide(frame["AMT_ANNUITY"], frame["AMT_INCOME_TOTAL"])
    frame["ANNUITY_CREDIT_RATIO"] = safe_divide(frame["AMT_ANNUITY"], frame["AMT_CREDIT"])
    frame["CREDIT_GOODS_RATIO"] = safe_divide(frame["AMT_CREDIT"], frame["AMT_GOODS_PRICE"])
    return frame


def prepare(frame, params):
    """Apply the notebook 02 steps in their original order.
    `params` is the content of configs/preparation_params.json."""
    frame = clean_days_employed(frame)
    frame, _ = convert_days_to_years(frame)
    frame = clean_code_gender(frame)
    frame = cap_income(frame, params["income_cap"]["value"])
    frame, _ = add_missingness_features(frame)
    frame = add_ratio_features(frame)
    frame = frame.drop(columns=params["dropped_cols"])
    return frame
