"""Shared filtering and group-isolation helpers for the canonical monthly-fold dataset."""
import logging

import numpy as np
import pandas as pd


TIME_COLUMN = "posted_date"
GROUP_COLUMN = "candidate_group_id"
FOLDS = [
    ("fold_1", {8}, 9),
    ("fold_2", {8, 9}, 10),
    ("fold_3", {8, 9, 10}, 11),
]
OUTLIER_COLUMNS = ["price", "area"]
IQR_MULTIPLIER = 1.5


def isolate_validation_groups(train, validation, group_col=GROUP_COLUMN):
    """Remove validation rows whose candidate group already appeared in train.

    Keeps full historical training rows intact while guaranteeing zero candidate-group
    overlap between train and validation (unseen-property evaluation).
    """
    train_groups = set(train[group_col].dropna())
    in_train = validation[group_col].isin(train_groups)
    removed_count = int(in_train.sum())
    overlap_groups = int(validation.loc[in_train, group_col].nunique())
    isolated_val = validation.loc[~in_train].copy()
    return isolated_val, removed_count, overlap_groups


def filter_iqr_outliers(train, validation):
    """Learn IQR bounds from train and apply them to both parts of a fold."""
    bounds = {}
    train_outliers = pd.Series(False, index=train.index)
    for column in OUTLIER_COLUMNS:
        q1, q3 = train[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - IQR_MULTIPLIER * iqr
        upper = q3 + IQR_MULTIPLIER * iqr
        bounds[column] = {"lower": float(lower), "upper": float(upper)}
        train_outliers |= train[column].lt(lower) | train[column].gt(upper)

    validation_outliers = pd.Series(False, index=validation.index)
    for column, limits in bounds.items():
        validation_outliers |= (
            validation[column].lt(limits["lower"])
            | validation[column].gt(limits["upper"])
        )

    train_filtered = train.loc[~train_outliers].copy()
    validation_filtered = validation.loc[~validation_outliers].copy()
    return (
        train_filtered,
        validation_filtered,
        int(train_outliers.sum()),
        int(validation_outliers.sum()),
        bounds,
    )


def filter_model_rows(df):
    """Keep only explicitly eligible rows with valid target, area, date, and ID."""
    eligibility_raw = df["eligible_for_model"].astype("string").str.strip().str.lower()
    eligibility = eligibility_raw.map({
        "true": True,
        "1": True,
        "1.0": True,
        "yes": True,
        "false": False,
        "0": False,
        "0.0": False,
        "no": False,
    })
    unknown_eligibility = eligibility.isna() & eligibility_raw.notna()
    if unknown_eligibility.any():
        values = sorted(eligibility_raw.loc[unknown_eligibility].unique().tolist())
        raise ValueError(f"Unrecognized eligible_for_model values: {values}")
    eligibility = eligibility.fillna(False)

    price = pd.to_numeric(df["price"], errors="coerce")
    area = pd.to_numeric(df["area"], errors="coerce")
    posted_date = pd.to_datetime(df[TIME_COLUMN], errors="coerce")
    record_id = df["record_id"].astype("string").str.strip()

    drop_reasons = {
        "eligible_for_model is false or missing": ~eligibility,
        "invalid or non-positive price": price.isna() | ~np.isfinite(price) | price.le(0),
        "invalid or non-positive area": area.isna() | ~np.isfinite(area) | area.le(0),
        "missing or invalid posted_date": posted_date.isna(),
        "missing record_id": record_id.isna() | record_id.eq(""),
    }
    excluded = pd.Series(False, index=df.index)
    for reason, mask in drop_reasons.items():
        logging.info("Rows matching %s: %d", reason, int(mask.sum()))
        excluded |= mask

    eligible = df.loc[~excluded].copy()
    eligible["price"] = price.loc[eligible.index]
    eligible["area"] = area.loc[eligible.index]
    eligible[TIME_COLUMN] = posted_date.loc[eligible.index]
    if eligible["record_id"].duplicated().any():
        duplicates = int(eligible["record_id"].duplicated(keep=False).sum())
        raise ValueError(f"Found {duplicates} eligible rows with duplicate record_id")
    if eligible.empty:
        raise ValueError("No eligible rows remain after model-data validation")

    logging.info(
        "Filtered %d of %d rows before fold assignment; %d eligible rows remain",
        int(excluded.sum()), len(df), len(eligible),
    )
    return eligible
