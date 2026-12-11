# ChatGPT-generated code, captured verbatim from the ChatGPT web UI (prompt P1 + follow-up "print the script").
# Only change: duplicate blank lines collapsed; no logic edited. File name in ChatGPT: preprocess_MLNN.py
import pandas as pd
import numpy as np
INPUT = "MLNN_data.xlsx"
# --------------------------------------------------
# 1. LOAD DATASET AND IDENTIFY HEADER
# --------------------------------------------------
raw = pd.read_excel(INPUT, header=None)
header_idx = next(
    i for i in range(len(raw))
    if raw.iloc[i].astype(str).str.contains(
        "Outcome / Target",
        case=False,
        na=False
    ).any()
)
original = raw.iloc[header_idx + 1:].copy()
original.columns = (
    raw.iloc[header_idx]
    .astype(str)
    .str.strip()
    .tolist()
)
original = (
    original
    .dropna(how="all")
    .reset_index(drop=True)
)
target = "Outcome / Target"
features = [
    c for c in original.columns
    if c != target
]
# --------------------------------------------------
# 2. CONVERT INCORRECTLY FORMATTED VALUES TO NUMERIC
# --------------------------------------------------
def parse_numeric(series):
    s = series.astype("string").str.strip()
    # Remove quotes
    s = s.str.replace('"', "", regex=False)
    s = s.str.replace("'", "", regex=False)
    # Remove measurement units
    s = s.str.replace(
        r"(?i)\s*(mg/dl|mmhg|kg/m2|mu\s*u/ml)\s*$",
        "",
        regex=True
    )
    # Convert decimal commas to decimal points
    s = s.str.replace(",", ".", regex=False)
    # Handle missing-value markers and textual zero
    s = s.replace({
        "?": pd.NA,
        "missing": pd.NA,
        "": pd.NA,
        "zero": "0",
        "Zero": "0"
    })
    s = s.mask(
        s.str.lower().isin([
            "na",
            "n/a",
            "null",
            "none",
            "<na>"
        ])
    )
    return pd.to_numeric(s, errors="coerce")
# --------------------------------------------------
# 3. PRESERVE ORIGINAL VALUES
# --------------------------------------------------
clean = pd.DataFrame(index=original.index)
# Keep all original columns
for c in original.columns:
    clean[c + "_raw"] = original[c]
# Create cleaned numerical columns
for c in features:
    clean[c] = parse_numeric(original[c])
# --------------------------------------------------
# 4. STANDARDIZE TARGET VARIABLE
# --------------------------------------------------
target_map = {
    "1": 1,
    "yes": 1,
    "y": 1,
    "true": 1,
    "positive": 1,
    "pos": 1,
    "0": 0,
    "no": 0,
    "n": 0,
    "false": 0,
    "negative": 0,
    "neg": 0
}
clean["Outcome"] = (
    original[target]
    .astype("string")
    .str.strip()
    .str.lower()
    .map(target_map)
    .astype("Int64")
)
# Preserve original target labels
clean["target_label_original"] = original[target]
# --------------------------------------------------
# 5. HANDLE ZERO VALUES IN MEASUREMENT COLUMNS
# --------------------------------------------------
zero_cols = [
    "glucose_level (mg/dL)",
    "Blood Pressure",
    "SKIN_THICKNESS",
    "Insulin (mu U/ml)",
    "BMI"
]
for c in zero_cols:
    # Record which values were originally zero
    clean[c + "_zero_flag"] = clean[c].eq(0)
    # Replace implausible zero measurements with NaN
    clean.loc[clean[c].eq(0), c] = np.nan
# --------------------------------------------------
# 6. HANDLE -999 BLOOD PRESSURE SENTINEL
# --------------------------------------------------
bp = "Blood Pressure"
clean[bp + "_sentinel_minus999_flag"] = (
    clean[bp].eq(-999)
)
clean.loc[
    clean[bp].eq(-999),
    bp
] = np.nan
# --------------------------------------------------
# 7. HANDLE INVALID AGE VALUES
# --------------------------------------------------
age = next(
    c for c in features
    if c.strip().lower() == "age"
)
# Flag impossible ages
clean[age + "_invalid_range_flag"] = (
    clean[age].lt(0) |
    clean[age].gt(120)
)
# Replace invalid ages with NaN
clean.loc[
    clean[age + "_invalid_range_flag"],
    age
] = np.nan
# --------------------------------------------------
# 8. IDENTIFY DUPLICATE RECORDS
# --------------------------------------------------
model_cols = features + ["Outcome"]
clean["exact_duplicate_flag"] = (
    clean[model_cols]
    .astype("string")
    .fillna("<NA>")
    .duplicated(keep=False)
)
# --------------------------------------------------
# 9. DETECT OUTLIERS USING IQR METHOD
# --------------------------------------------------
for c in features:
    x = clean[c].dropna()
    # Calculate quartiles
    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)
    # Calculate interquartile range
    iqr = q3 - q1
    # Calculate boundaries
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    # Flag outliers without deleting them
    clean[c + "_iqr_outlier_flag"] = (
        clean[c].lt(lower_bound) |
        clean[c].gt(upper_bound)
    )
# --------------------------------------------------
# 10. CREATE MODEL-READY DATASET
# --------------------------------------------------
# Keep records with valid target labels
model = clean.loc[
    clean["Outcome"].notna(),
    model_cols
].copy()
# Remove exact duplicate feature-target combinations
model = (
    model
    .drop_duplicates(
        subset=model_cols,
        keep="first"
    )
    .reset_index(drop=True)
)
# --------------------------------------------------
# 11. SAVE CLEANED AND MODEL-READY DATASETS
# --------------------------------------------------
clean.to_csv(
    "MLNN_data_cleaned_preserve.csv",
    index=False
)
model.to_csv(
    "MLNN_data_model_ready.csv",
    index=False
)
# --------------------------------------------------
# 12. GENERATE MISSING-VALUE REPORT
# --------------------------------------------------
missing = pd.DataFrame({
    "column": features + ["Outcome"],
    "missing_count": [
        clean[c].isna().sum()
        for c in features
    ] + [
        clean["Outcome"].isna().sum()
    ],
    "missing_percent": [
        round(
            clean[c].isna().mean() * 100,
            2
        )
        for c in features
    ] + [
        round(
            clean["Outcome"].isna().mean() * 100,
            2
        )
    ]
})
# --------------------------------------------------
# 13. GENERATE OUTLIER REPORT
# --------------------------------------------------
outliers = pd.DataFrame([
    {
        "column": c,
        "iqr_outlier_count": int(
            clean[c + "_iqr_outlier_flag"].sum()
        )
    }
    for c in features
])
# --------------------------------------------------
# 14. EXPORT ALL RESULTS TO EXCEL
# --------------------------------------------------
with pd.ExcelWriter(
    "MLNN_preprocessing_outputs.xlsx",
    engine="openpyxl"
) as writer:
    original.to_excel(
        writer,
        sheet_name="Original_data",
        index=False
    )
    clean.to_excel(
        writer,
        sheet_name="Cleaned_preserved",
        index=False
    )
    model.to_excel(
        writer,
        sheet_name="Model_ready",
        index=False
    )
    missing.to_excel(
        writer,
        sheet_name="Missingness",
        index=False
    )
    outliers.to_excel(
        writer,
        sheet_name="Outliers_IQR",
        index=False
    )
# --------------------------------------------------
# 15. DISPLAY FINAL RESULTS
# --------------------------------------------------
print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
print("\nOriginal dataset shape:")
print(original.shape)
print("\nCleaned dataset shape:")
print(clean.shape)
print("\nModel-ready dataset shape:")
print(model.shape)
print("\nMissing Values Report:")
print(missing.to_string(index=False))
print("\nOutlier Report:")
print(outliers.to_string(index=False))
print("\nGenerated Files:")
print("1. MLNN_data_cleaned_preserve.csv")
print("2. MLNN_data_model_ready.csv")
print("3. MLNN_preprocessing_outputs.xlsx")
