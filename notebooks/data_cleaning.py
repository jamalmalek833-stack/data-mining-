# ================================================================
# Kepler Dataset - Initial Data Cleaning
# Works with the ORIGINAL file: cumulative.csv
# Output: kepler_cleaned_final.csv
# ================================================================

from pathlib import Path
import pandas as pd


# ----------------------------------------------------------------
# 1) Find the original CSV file
# ----------------------------------------------------------------
FILE_NAME = "cumulative.csv"


def find_input_file():
    """Find cumulative.csv in Kaggle input folders or the current folder."""
    possible_paths = [
        Path(FILE_NAME),
        Path("/kaggle/working") / FILE_NAME,
        Path("/mnt/data") / FILE_NAME,
    ]

    for path in possible_paths:
        if path.is_file():
            return path

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        matches = list(kaggle_input.rglob(FILE_NAME))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        "لم أجد cumulative.csv. ارفع ملف البيانات الأصلي إلى Kaggle "
        "وتأكد أن اسمه cumulative.csv، أو عدّل FILE_NAME في بداية الكود."
    )


# ----------------------------------------------------------------
# 2) Columns to keep
#    IDs and the target column are deliberately preserved.
# ----------------------------------------------------------------
FINAL_COLUMNS = [
    "rowid", "kepid", "kepoi_name", "koi_disposition",
    "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec",
    "koi_period", "koi_period_err1", "koi_period_err2",
    "koi_time0bk", "koi_time0bk_err1", "koi_time0bk_err2",
    "koi_impact", "koi_impact_err1", "koi_impact_err2",
    "koi_duration", "koi_duration_err1", "koi_duration_err2",
    "koi_depth", "koi_depth_err1", "koi_depth_err2",
    "koi_prad", "koi_prad_err1", "koi_prad_err2",
    "koi_teq",
    "koi_insol", "koi_insol_err1", "koi_insol_err2",
    "koi_model_snr",
    "koi_steff", "koi_steff_err1", "koi_steff_err2",
    "koi_slogg", "koi_slogg_err1", "koi_slogg_err2",
    "koi_srad", "koi_srad_err1", "koi_srad_err2",
    "ra", "dec", "koi_kepmag",
]

# These are columns used as identifiers or target, not ordinary numeric features.
ID_COLUMNS = ["rowid", "kepid", "kepoi_name"]
TARGET_COLUMN = "koi_disposition"

# Error-margin columns with actual data in the original file (20 columns).
ERROR_COLUMNS = [
    "koi_period_err1", "koi_period_err2",
    "koi_time0bk_err1", "koi_time0bk_err2",
    "koi_impact_err1", "koi_impact_err2",
    "koi_duration_err1", "koi_duration_err2",
    "koi_depth_err1", "koi_depth_err2",
    "koi_prad_err1", "koi_prad_err2",
    "koi_insol_err1", "koi_insol_err2",
    "koi_steff_err1", "koi_steff_err2",
    "koi_slogg_err1", "koi_slogg_err2",
    "koi_srad_err1", "koi_srad_err2",
]

# The 23 main columns. Missing values in these columns cause the row to be removed.
# Missing values in ERROR_COLUMNS are imputed with the column median instead.
CORE_REQUIRED_COLUMNS = [
    "rowid", "kepid", "kepoi_name", "koi_disposition",
    "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec",
    "koi_period", "koi_time0bk", "koi_impact", "koi_duration",
    "koi_depth", "koi_prad", "koi_teq", "koi_insol", "koi_model_snr",
    "koi_steff", "koi_slogg", "koi_srad", "ra", "dec", "koi_kepmag",
]

NUMERIC_COLUMNS = [
    col for col in FINAL_COLUMNS
    if col not in ID_COLUMNS + [TARGET_COLUMN]
]


# ----------------------------------------------------------------
# 3) Basic validation for clearly invalid values
#    These rules are conservative; they do not remove statistical outliers.
# ----------------------------------------------------------------
def find_invalid_rows(data):
    invalid = pd.Series(False, index=data.index)

    # Orbital period, duration, radius and temperatures must be positive.
    positive_columns = [
        "koi_period", "koi_duration", "koi_prad", "koi_teq",
        "koi_steff", "koi_srad",
    ]
    for column in positive_columns:
        invalid |= data[column].notna() & (data[column] <= 0)

    # Depth and stellar insolation cannot be negative.
    for column in ["koi_depth", "koi_insol"]:
        invalid |= data[column].notna() & (data[column] < 0)

    # Kepler flags are binary values (0 or 1).
    flag_columns = [
        "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec"
    ]
    for column in flag_columns:
        invalid |= data[column].notna() & ~data[column].isin([0, 1])

    # Equatorial coordinates must be within their valid ranges.
    invalid |= data["ra"].notna() & ((data["ra"] < 0) | (data["ra"] > 360))
    invalid |= data["dec"].notna() & ((data["dec"] < -90) | (data["dec"] > 90))

    # Keep only the three expected classification labels.
    valid_labels = {"CONFIRMED", "CANDIDATE", "FALSE POSITIVE"}
    invalid |= data[TARGET_COLUMN].notna() & ~data[TARGET_COLUMN].isin(valid_labels)

    return invalid.fillna(False)


# ----------------------------------------------------------------
# 4) Run the cleaning process
# ----------------------------------------------------------------
def main():
    input_path = find_input_file()
    if Path("/kaggle/working").exists():
        output_path = Path("/kaggle/working/kepler_cleaned_final.csv")
    elif Path("/mnt/data").exists():
        output_path = Path("/mnt/data/kepler_cleaned_final.csv")
    else:
        output_path = Path.cwd() / "kepler_cleaned_final.csv"

    print("تم العثور على ملف البيانات:", input_path)
    data = pd.read_csv(input_path, low_memory=False)

    rows_before = len(data)
    columns_before = len(data.columns)
    original_columns = list(data.columns)

    print("\n========== قبل التنظيف ==========")
    print(f"عدد السجلات: {rows_before:,}")
    print(f"عدد الأعمدة: {columns_before:,}")

    # Make sure this is the expected original Kepler dataset.
    missing_required = [col for col in FINAL_COLUMNS if col not in data.columns]
    if missing_required:
        raise ValueError(
            "الملف لا يحتوي على الأعمدة المطلوبة التالية: "
            + ", ".join(missing_required)
        )

    # Convert measurement and error-margin columns to numeric values.
    # Any non-numeric text becomes NaN and is handled in later steps.
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # A) Remove exact duplicate records only.
    # Do NOT deduplicate by kepid: one star may have multiple KOI records.
    duplicates_removed = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()

    # B) Keep the required feature, ID, and target columns.
    # This removes metadata columns and the two completely empty teq error columns.
    columns_removed = [col for col in original_columns if col not in FINAL_COLUMNS]
    data = data[FINAL_COLUMNS].copy()

    # C) Remove rows with clearly invalid values.
    invalid_mask = find_invalid_rows(data)
    invalid_rows_removed = int(invalid_mask.sum())
    data = data.loc[~invalid_mask].copy()

    # D) Remove rows missing values in the main columns.
    # Error-margin columns are intentionally excluded from this step.
    rows_before_missing = len(data)
    data = data.dropna(subset=CORE_REQUIRED_COLUMNS).copy()
    missing_core_rows_removed = rows_before_missing - len(data)

    # E) Impute missing values in the 20 error-margin columns with each
    #    column's median. This avoids deleting more records unnecessarily.
    missing_error_values_before = int(data[ERROR_COLUMNS].isna().sum().sum())
    medians_used = {}

    for column in ERROR_COLUMNS:
        median_value = data[column].median()
        if pd.isna(median_value):
            raise ValueError(
                f"لا يمكن حساب Median للعمود {column} لأنه فارغ بالكامل."
            )
        medians_used[column] = median_value
        data[column] = data[column].fillna(median_value)

    # F) Reset the row index and save the final file.
    data = data[FINAL_COLUMNS].reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False, encoding="utf-8")

    # ----------------------------------------------------------------
    # 5) Final quality checks
    # ----------------------------------------------------------------
    saved_data = pd.read_csv(output_path, low_memory=False)

    assert saved_data.shape == data.shape, "حجم الملف بعد الحفظ غير مطابق!"
    assert saved_data.isna().sum().sum() == 0, "ما زالت توجد قيم ناقصة!"
    assert not saved_data.duplicated().any(), "ما زالت توجد سجلات مكررة!"
    assert all(col in saved_data.columns for col in ID_COLUMNS), "تم فقدان عمود ID!"
    assert TARGET_COLUMN in saved_data.columns, "عمود التصنيف غير موجود!"
    assert saved_data["rowid"].is_unique, "يوجد تكرار في rowid!"
    assert len(ERROR_COLUMNS) == 20, "عدد أعمدة هامش الخطأ غير صحيح!"
    assert all(col in saved_data.columns for col in ERROR_COLUMNS)

    rows_after = len(saved_data)
    columns_after = len(saved_data.columns)
    total_rows_removed = rows_before - rows_after

    print("\n========== تقرير التنظيف ==========")
    print(f"السجلات المكررة المحذوفة: {duplicates_removed:,}")
    print(f"السجلات ذات القيم غير المنطقية المحذوفة: {invalid_rows_removed:,}")
    print(f"السجلات التي حُذفت بسبب نقص بيانات الأعمدة الأساسية: {missing_core_rows_removed:,}")
    print(f"إجمالي السجلات المحذوفة: {total_rows_removed:,}")

    print(f"\nعدد الأعمدة قبل التنظيف: {columns_before:,}")
    print(f"عدد الأعمدة بعد التنظيف: {columns_after:,}")
    print(f"عدد الأعمدة المحذوفة: {len(columns_removed):,}")
    print("أسماء الأعمدة المحذوفة:")
    for column in columns_removed:
        print(" -", column)

    print(f"\nأعمدة هامش الخطأ التي تم الاحتفاظ بها: {len(ERROR_COLUMNS)}")
    print(f"القيم الناقصة التي عُوّضت بالـ Median: {missing_error_values_before:,}")
    print(f"القيم الناقصة بعد التنظيف: {int(saved_data.isna().sum().sum()):,}")

    print("\nتوزيع فئات التصنيف:")
    print(saved_data[TARGET_COLUMN].value_counts().to_string())

    print("\n========== بعد التنظيف ==========")
    print(f"حجم البيانات النهائي: {rows_after:,} سجل × {columns_after:,} عمود")
    print("أعمدة ID المحفوظة:", ", ".join(ID_COLUMNS))
    print("عمود التصنيف المحفوظ:", TARGET_COLUMN)
    print("تم حفظ الملف النهائي في:", output_path.resolve())
    print("\nتم فحص الملف بعد إعادة فتحه، وجميع اختبارات السلامة نجحت.")


if __name__ == "__main__":
    main()
