"""Review canonical price labels and export the monthly expanding-window folds.

Run from the project root:
    python data_preprocessed/rebuild_monthly_fold.py
"""
from pathlib import Path
import json
import logging
import re
import unicodedata

import numpy as np
import pandas as pd

from monthly_fold_utils import (
    FOLDS,
    GROUP_COLUMN,
    TIME_COLUMN,
    filter_iqr_outliers,
    filter_model_rows,
    isolate_validation_groups,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "canonical_all.csv"
OUTPUT = ROOT / "data" / "processed" / "monthly_fold"
PRICE_MATCH_TOLERANCE = 0.03
VIETNAM_COORDINATE_BOUNDS = {
    "latitude": (8.0, 24.0),
    "longitude": (102.0, 110.0),
}

# Hạ chữ thường, đổi đ thành d và bỏ dấu
def normalize_text(value):
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFD", str(value).lower().replace("đ", "d"))
    return "".join(char for char in text if unicodedata.category(char) != "Mn")

# Hàm này nhận chuỗi và parse số kiểu Việt Nam
def parse_number(value):
    if "," in value:
        value = value.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", value):
        value = value.replace(".", "")
    try:
        number = float(value)
    except ValueError:
        return np.nan
    return number if np.isfinite(number) else np.nan

# Tìm trong tiêu đề các giá tính bằng tỷ ví dụ: "5,2 tỷ" → [5.2]
def title_billion_prices(title):
    normalized = normalize_text(title)
    prices = []
    for match in re.finditer(r"(?<![\w])([\d.,]+)\s*ty\b", normalized):
        value = parse_number(match.group(1))
        if np.isfinite(value) and value > 0:
            prices.append(value)
    return prices

# Tìm giá triệu đồng/m² trong tiêu đề, ví dụ "120tr/m2" hoặc "85 trieu/m2" → [120], [85]
def title_unit_million_prices(title):
    """Extract explicit per-m2 million prices such as '120tr/m2' or '85 trieu/m2'."""
    normalized = normalize_text(title)
    prices = []
    for match in re.finditer(r"(?<![\w])([\d.,]+)\s*(?:tr|trieu)\s*/\s*m(?:2|²)\b", normalized):
        value = parse_number(match.group(1))
        if np.isfinite(value) and value > 0:
            prices.append(value)
    return prices

# Sửa các giá trị raw_price bị sai sót, nếu dữ liệu title có vẻ đúng
def review_and_correct_price_labels(df):
    """Correct only raw-million prices strongly corroborated by the title."""
    required = {"record_id", "raw__price", "price", "price_status", "title"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"canonical_all.csv is missing price-review columns: {sorted(missing)}")

    cleaned = df.copy()
    audit_rows = []
    for index, row in cleaned.iterrows():
        raw_price = normalize_text(row["raw__price"])
        status = str(row["price_status"]).strip().lower()
        if status != "parsed_total" or "trieu" not in raw_price:
            continue

        title_prices = title_billion_prices(row["title"])
        title_unit_prices = title_unit_million_prices(row["title"])
        if not title_prices and not title_unit_prices:
            continue

        # raw_amount là số trong giá thô. Với "5,2 triệu" thì raw_amount = 5.2. 
        # Giá trong tiêu đề được coi là khớp nếu lệch ≤ 3% so với raw_amount
        raw_match = re.fullmatch(r"([\d.,]+)\s*trieu", raw_price)
        raw_amount = parse_number(raw_match.group(1)) if raw_match else np.nan
        matching_title_prices = []
        matching_unit_prices = []
        if np.isfinite(raw_amount) and raw_amount > 0:
            # Các giá tỷ trong tiêu đề khớp với giá thô
            matching_title_prices = [
                price for price in title_prices
                if abs(price - raw_amount) / raw_amount <= PRICE_MATCH_TOLERANCE
            ]
            # Các giá triệu/m² trong tiêu đề khớp với giá thô
            matching_unit_prices = [
                price for price in title_unit_prices
                if abs(price - raw_amount) / raw_amount <= PRICE_MATCH_TOLERANCE
            ]

        old_price = pd.to_numeric(pd.Series([row["price"]]), errors="coerce").iloc[0]
        area_val = pd.to_numeric(pd.Series([row.get("area", np.nan)]), errors="coerce").iloc[0]
        corrected = False
        proposed_price = np.nan
        # Nhánh 1: tiêu đề có đúng 1 giá "tỷ" khớp
        if len(matching_title_prices) == 1:
            corrected = True
            proposed_price = raw_amount
            cleaned.at[index, "price"] = proposed_price
            cleaned.at[index, "price_status"] = "corrected_title_unit_mismatch"
            reason = (
                "Raw price is in million units, while the sole matching title "
                "amount is in billion units."
            )

        # Nhánh 2: tiêu đề có đúng 1 giá "triệu/m²" khớp và có diện tích
        elif len(matching_unit_prices) == 1 and np.isfinite(area_val) and area_val > 0:
            corrected = True
            proposed_price = raw_amount * area_val / 1000.0
            cleaned.at[index, "price"] = proposed_price
            cleaned.at[index, "price_status"] = "corrected_title_unit_price_per_m2"
            reason = (
                "Raw price omitted '/m2' unit, while title explicitly states matching "
                "million/m2 unit price; converted using listing area."
            )

        # Nhánh 3: các trường hợp còn lại, không sửa
        elif not raw_match:
            reason = "Raw million-unit value is not a single unambiguous amount."
        elif len(matching_title_prices) > 1 or len(matching_unit_prices) > 1:
            reason = "Multiple title amounts match the raw value; manual review required."
        else:
            reason = "Title does not corroborate the raw amount; manual review required."

        # Ghi sổ kiểm toán
        audit_rows.append({
            "record_id": row["record_id"],
            "raw__price": row["raw__price"],
            "old_price": old_price,
            "proposed_price": proposed_price,
            "new_price": proposed_price if corrected else old_price,
            "price_status_before": row["price_status"],
            "price_status_after": cleaned.at[index, "price_status"],
            "title_prices_billion": json.dumps(title_prices),
            "auto_corrected": corrected,
            "review_status": "auto_corrected" if corrected else "manual_review_required",
            "reason": reason,
            "title": row["title"],
        })

    # Tính lại cột phụ thuộc
    # Giá đã đổi nên price_per_m2 và log_price phải tính lại cho khớp.
    if "price_per_m2" in cleaned.columns:
        cleaned["price_per_m2"] = cleaned["price"] * 1000 / cleaned["area"]
    if "log_price" in cleaned.columns:
        cleaned["log_price"] = np.log1p(cleaned["price"])
    return cleaned, pd.DataFrame(audit_rows)

# Việc làm: giữ toạ độ nằm trong khung Việt Nam, đặt phần còn lại về NaN
def clean_coordinates(df):
    """Keep complete numeric coordinates within a broad Vietnam bounding box."""
    required = {"latitude", "longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"canonical_all.csv is missing coordinate columns: {sorted(missing)}")

    cleaned = df.copy()
    latitude = pd.to_numeric(cleaned["latitude"], errors="coerce")
    longitude = pd.to_numeric(cleaned["longitude"], errors="coerce")
    valid = (
        latitude.between(*VIETNAM_COORDINATE_BOUNDS["latitude"])
        & longitude.between(*VIETNAM_COORDINATE_BOUNDS["longitude"])
    )
    invalid_complete = latitude.notna() & longitude.notna() & ~valid
    cleaned["latitude"] = latitude.where(valid)
    cleaned["longitude"] = longitude.where(valid)
    return cleaned, int(invalid_complete.sum())

# Chia dữ liệu theo thời gian, cắt bỏ tin trùng giữa hai tập, kiểm tra không rò rỉ, rồi lưu thành 3 cặp train/validation.
def export_folds(cleaned):
    required = {
        TIME_COLUMN, "record_id", "price", "area", GROUP_COLUMN,
        "eligible_for_model",
    }
    missing = required - set(cleaned.columns)
    if missing:
        raise ValueError(f"canonical_all.csv is missing fold columns: {sorted(missing)}")

    # Giữ lại dòng đủ điều kiện
    eligible = filter_model_rows(cleaned)
    eligible = eligible.sort_values([TIME_COLUMN, "record_id"], kind="stable")
    eligible["_month"] = eligible[TIME_COLUMN].dt.month
    eligible["_group"] = eligible[GROUP_COLUMN].fillna(eligible["record_id"])

    OUTPUT.mkdir(parents=True, exist_ok=True)
    fold_summary = []
    for name, train_months, validation_month in FOLDS:
        train_full = eligible.loc[eligible["_month"].isin(train_months)].drop(
            columns=["_month", "_group"]
        )
        validation_raw = eligible.loc[eligible["_month"].eq(validation_month)].drop(
            columns=["_month", "_group"]
        )
        if train_full.empty or validation_raw.empty:
            raise ValueError(f"{name} has empty train or validation data")

        # Hàm lấy danh sách mã có trong train, rồi xoá khỏi validation mọi tin có candidate_group_id đó.
        validation_full, shared_val_rows_removed, shared_groups_detected = (
            isolate_validation_groups(train_full, validation_raw, group_col=GROUP_COLUMN)
        )
        if validation_full.empty:
            raise ValueError(f"{name} validation became empty after group isolation")
        if train_full[TIME_COLUMN].max() >= validation_full[TIME_COLUMN].min():
            raise ValueError(f"{name} violates chronological order")
        overlap_full = set(train_full[GROUP_COLUMN].dropna()) & set(validation_full[GROUP_COLUMN].dropna())
        if overlap_full:
            raise ValueError(f"{name} still has {len(overlap_full)} overlapping candidate groups")

        # Also export IQR-filtered subset strictly for secondary historical scope reporting.
        train_iqr, validation_iqr, train_removed, validation_removed, bounds = (
            filter_iqr_outliers(train_full, validation_full)
        )
        if train_iqr.empty or validation_iqr.empty:
            raise ValueError(f"{name} became empty after IQR outlier filtering")

        area_upper = bounds["area"]["upper"]
        val_area_scoped = validation_full.loc[validation_full["area"].le(area_upper)]

        folder = OUTPUT / name
        folder.mkdir(parents=True, exist_ok=True)
        # Export only full group-isolated splits (NO target/outlier filtering on disk).
        train_full.to_csv(folder / "train_full.csv", index=False, encoding="utf-8-sig")
        validation_full.to_csv(folder / "validation_full.csv", index=False, encoding="utf-8-sig")

        fold_summary.append({
            "fold": name,
            "train_full_rows": len(train_full),
            "validation_raw_rows": len(validation_raw),
            "validation_shared_group_rows_removed": shared_val_rows_removed,
            "shared_groups_removed": shared_groups_detected,
            "validation_full_rows": len(validation_full),
            "shared_candidate_groups": len(overlap_full),
            "validation_area_scoped_rows": len(val_area_scoped),
            "validation_area_scoped_coverage_pct": round(len(val_area_scoped) / len(validation_full) * 100.0, 2),
            "train_rows": len(train_iqr),
            "validation_rows": len(validation_iqr),
            "validation_iqr_coverage_pct": round(len(validation_iqr) / len(validation_full) * 100.0, 2),
            "train_outliers_removed": train_removed,
            "validation_outliers_removed": validation_removed,
            "iqr_bounds": json.dumps(bounds),
        })
        logging.info(
            "%s: full train/val=%d/%d (removed %d shared-group val rows across %d groups; remaining overlap=%d), "
            "area<=%.1fm2 val=%d (%.1f%%), IQR train/val=%d/%d (%.1f%%)",
            name, len(train_full), len(validation_full), shared_val_rows_removed,
            shared_groups_detected, len(overlap_full), area_upper,
            len(val_area_scoped), len(val_area_scoped) / len(validation_full) * 100.0,
            len(train_iqr), len(validation_iqr), len(validation_iqr) / len(validation_full) * 100.0,
        )
    pd.DataFrame(fold_summary).to_csv(
        OUTPUT / "fold_summary.csv", index=False, encoding="utf-8-sig"
    )


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Canonical dataset not found: {SOURCE}")

    canonical = pd.read_csv(SOURCE, low_memory=False)
    cleaned, price_audit = review_and_correct_price_labels(canonical)
    cleaned, invalid_coordinates = clean_coordinates(cleaned)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUTPUT / "canonical_all_cleaned.csv", index=False, encoding="utf-8-sig")
    price_audit.to_csv(OUTPUT / "price_label_review.csv", index=False, encoding="utf-8-sig")
    corrected_count = int(price_audit["auto_corrected"].sum()) if not price_audit.empty else 0
    logging.info(
        "Price-label review: %d candidates, %d auto-corrected, %d require manual review",
        len(price_audit), corrected_count, len(price_audit) - corrected_count,
    )
    logging.info(
        "Coordinate cleanup: %d complete coordinate pairs outside Vietnam bounds were set missing",
        invalid_coordinates,
    )
    export_folds(cleaned)
    logging.info("Cleaned canonical, audit, and folds written under %s", OUTPUT)


if __name__ == "__main__":
    main()
