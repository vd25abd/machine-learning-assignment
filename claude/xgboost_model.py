"""Task 3.3 - XGBoost: baseline, randomised hyper-parameter search, final model, boosting-iteration curves."""
import time, warnings
import numpy as np, pandas as pd
from scipy.stats import randint, uniform, loguniform
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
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

# ---- shared modelling utilities (inlined from the former modeling module) ----
import pickle, time
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, log_loss, confusion_matrix)

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
N_ITER = 40            # random-search candidates per model per split
SCORING = "roc_auc"    # threshold-free, robust to the 65/35 class imbalance


def load_xy():
    df = pd.read_csv(PROCESSED)
    return df[FEATURES], df[TARGET].astype(int)


def get_split(test_size):
    X, y = load_xy()
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def metrics(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba),
            "pr_auc": average_precision_score(y, proba), "log_loss": log_loss(y, np.clip(proba, 1e-6, 1 - 1e-6))}


def save_results(name, obj):
    with open(MET_DIR / f"{name}_results.pkl", "wb") as f:
        pickle.dump(obj, f)


def load_results(name):
    with open(MET_DIR / f"{name}_results.pkl", "rb") as f:
        return pickle.load(f)


warnings.filterwarnings("ignore")
POS_W = 500 / 268   # neg/pos ratio in the full processed data (~1.87); documented class-imbalance option

PARAM_DIST = {
    "n_estimators": randint(100, 601),            # boosting rounds
    "max_depth": randint(2, 7),                   # tree depth (weak learners)
    "learning_rate": loguniform(0.01, 0.3),       # shrinkage of each tree's contribution
    "subsample": uniform(0.6, 0.4),               # row subsampling per tree
    "colsample_bytree": uniform(0.5, 0.5),        # feature subsampling per tree
    "min_child_weight": randint(1, 11),           # min hessian sum in a child: regularises splits
    "gamma": uniform(0, 2),                       # min loss reduction required to split
    "reg_alpha": loguniform(1e-3, 10),            # L1 penalty on leaf weights
    "reg_lambda": loguniform(0.1, 20),            # L2 penalty on leaf weights
    "scale_pos_weight": [1.0, POS_W],             # class-imbalance weighting
}


def make_model(**kw):
    # XGBoost handles NaN natively (learns a default direction per split) -> no imputation needed
    return XGBClassifier(objective="binary:logistic", eval_metric=["logloss", "auc"], tree_method="hist",
                         random_state=SEED, n_jobs=1, **kw)


def main():
    out = {}
    for name, ts in SPLITS.items():
        Xtr, Xte, ytr, yte = get_split(ts)
        r = {"split": name, "n_train": len(Xtr), "n_test": len(Xte)}

        base = make_model().fit(Xtr, ytr)                        # library defaults
        r["baseline"] = {"train": metrics(ytr, base.predict_proba(Xtr)[:, 1]),
                         "test": metrics(yte, base.predict_proba(Xte)[:, 1])}

        t0 = time.time()
        search = RandomizedSearchCV(make_model(), PARAM_DIST, n_iter=N_ITER, scoring=SCORING, cv=CV,
                                    random_state=SEED, n_jobs=1, refit=False, return_train_score=True)
        search.fit(Xtr, ytr)
        r["search_seconds"] = time.time() - t0
        r["best_params"] = search.best_params_
        r["best_cv_auc"] = search.best_score_
        r["cv_results"] = pd.DataFrame(search.cv_results_)[["params", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]]

        # final model: fixed number of rounds from the search (no early stopping -> the test set never influences
        # model selection); train + test curves are recorded purely for diagnostics
        final = make_model(**r["best_params"])
        final.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xte, yte)], verbose=False)
        ev = final.evals_result()
        r["curves"] = {"train_logloss": ev["validation_0"]["logloss"], "test_logloss": ev["validation_1"]["logloss"],
                       "train_auc": ev["validation_0"]["auc"], "test_auc": ev["validation_1"]["auc"]}
        ptr, pte = final.predict_proba(Xtr)[:, 1], final.predict_proba(Xte)[:, 1]
        r["tuned"] = {"train": metrics(ytr, ptr), "test": metrics(yte, pte)}
        r["y_test"], r["proba_test"], r["proba_train"], r["y_train"] = yte.values, pte, ptr, ytr.values
        r["base_proba_test"] = base.predict_proba(Xte)[:, 1]
        r["importance"] = dict(zip(FEATURES, final.feature_importances_))
        out[name] = r
        print(f"[XGB {name}] best CV AUC={r['best_cv_auc']:.4f} test AUC={r['tuned']['test']['roc_auc']:.4f} "
              f"(baseline {r['baseline']['test']['roc_auc']:.4f}) params={r['best_params']}")
    save_results("xgb", out)


if __name__ == "__main__":
    main()
