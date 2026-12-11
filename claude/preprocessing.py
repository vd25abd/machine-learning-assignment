"""Task 1 - load the raw workbook, repair formats, document every change, save datasets."""
import json, re
import numpy as np, pandas as pd
# ---- shared constants and paths (inlined from the former common module) ----
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset"
FIG_DIR = ROOT / "outputs" / "figures" / "claude"
MET_DIR = ROOT / "outputs" / "metrics" / "claude"
for d in (FIG_DIR, MET_DIR):
    d.mkdir(parents=True, exist_ok=True)

ORIGINAL = DATA_DIR / "original_dataset.xlsx"
CLEANED = DATA_DIR / "cleaned_dataset.csv"        # formats repaired, nothing imputed
PROCESSED = DATA_DIR / "processed_dataset.csv"    # + physiologically impossible zeros -> NaN
TARGET = "Outcome"
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigree", "Age"]
# Zero is physiologically impossible for these -> treated as missing (not for Pregnancies)
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
SEED = 42
SPLITS = {"80/20": 0.20, "70/30": 0.30}   # name -> test_size

PALETTE = {"Negative": "#4C72B0", "Positive": "#DD8452"}


TARGET_MAP = {"1": 1, "0": 0, "yes": 1, "no": 0, "pos": 1, "neg": 0, "positive": 1,
              "negative": 0, "true": 1, "false": 0}
MISSING_TOKENS = {"?", "missing", "nan", "", "none", "na", "n/a"}


def to_number(v):
    """Parse '115 mg/dL', '"0.627"', '43,1', '28.1 kg/m2', 'zero' ... -> float (NaN if unrecoverable)."""
    if pd.isna(v):
        return np.nan
    s = str(v).strip().strip('"').strip("'").strip().lower()
    if s in MISSING_TOKENS:
        return np.nan
    if s == "zero":
        return 0.0
    s = s.replace(",", ".")
    m = re.search(r"-?\d+(\.\d+)?", s)
    return float(m.group()) if m else np.nan


def load_raw():
    raw = pd.read_excel(ORIGINAL, header=None, dtype=object)
    raw = raw.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    raw.columns = raw.iloc[0].astype(str).str.strip()
    return raw.iloc[1:].reset_index(drop=True)


def main():
    raw = load_raw()
    log = {}
    log["raw_shape"] = list(raw.shape)
    log["raw_columns"] = raw.columns.tolist()
    log["raw_exact_duplicates"] = int(raw.duplicated().sum())

    df = raw.copy()
    df.columns = FEATURES + [TARGET]

    audit = []
    for c in FEATURES:
        s = df[c].astype(str).str.strip()
        non_clean = ~s.str.fullmatch(r"-?\d+(\.\d+)?")
        parsed = df[c].map(to_number)
        audit.append({
            "column": c,
            "entries_in_wrong_format": int(non_clean.sum()),
            "recovered_by_parsing": int((non_clean & parsed.notna()).sum()),
            "true_missing_tokens": int((non_clean & parsed.isna()).sum()),
            "examples": df.loc[non_clean, c].astype(str).str.strip().drop_duplicates().head(5).tolist(),
        })
        df[c] = parsed
    log["format_audit"] = audit

    t = df[TARGET].astype(str).str.strip().str.lower()
    log["target_labels_original"] = df[TARGET].astype(str).str.strip().value_counts().to_dict()
    df[TARGET] = t.map(TARGET_MAP)
    log["target_unmapped"] = int(df[TARGET].isna().sum())
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)

    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log["duplicates_removed_after_cleaning"] = n0 - len(df)
    log["rows_after_cleaning"] = len(df)

    df.to_csv(CLEANED, index=False)

    proc = df.copy()
    zero_counts = {}
    for c in ZERO_AS_MISSING:
        z = proc[c] == 0
        zero_counts[c] = int(z.sum())
        proc.loc[z, c] = np.nan
    log["impossible_zeros_set_to_nan"] = zero_counts
    # sentinel / out-of-range values (e.g. BloodPressure = -999, Age = -25 or 500) -> NaN
    invalid = {"BloodPressure": proc["BloodPressure"] < 0,
               "Age": (proc["Age"] < 18) | (proc["Age"] > 100),
               "Pregnancies": (proc["Pregnancies"] < 0) | (proc["Pregnancies"] > 25)}
    log["invalid_values_set_to_nan"] = {}
    for c, m in invalid.items():
        log["invalid_values_set_to_nan"][c] = {"count": int(m.sum()), "values": sorted(proc.loc[m, c].unique().tolist())}
        proc.loc[m, c] = np.nan
    log["missing_after_processing"] = proc[FEATURES].isna().sum().to_dict()
    log["missing_pct_after_processing"] = (proc[FEATURES].isna().mean() * 100).round(2).to_dict()
    proc.to_csv(PROCESSED, index=False)

    (MET_DIR / "preprocessing_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
