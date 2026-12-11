"""Task 3.2 - Random Forest: baseline, randomised hyper-parameter search, final model, two split fractions."""
import time, json, warnings
warnings.filterwarnings("ignore", message=".*Some inputs do not have OOB.*")
import numpy as np, pandas as pd
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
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


PARAM_DIST = {
    "clf__n_estimators": randint(100, 701),        # number of trees: variance reduction, diminishing returns
    "clf__max_depth": [None, 3, 4, 5, 6, 8, 10, 14],   # tree depth: main complexity / overfitting control
    "clf__min_samples_split": randint(2, 21),      # min samples to split a node
    "clf__min_samples_leaf": randint(1, 16),       # min samples per leaf: smooths predictions
    "clf__max_features": ["sqrt", "log2", 0.5, 0.7],   # feature subsampling per split: tree decorrelation
    "clf__class_weight": [None, "balanced", "balanced_subsample"],  # reweights minority class
}


def make_pipe(**kw):
    # median imputation is fitted on the training fold only (no leakage); indicators keep "was missing" signal
    return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                     ("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1, **kw))])


def oob_curve(Xtr, ytr, params):
    """Out-of-bag error as the forest grows (training-side validation curve for bagging)."""
    imp = SimpleImputer(strategy="median", add_indicator=True).fit(Xtr)
    Xi = imp.transform(Xtr)
    p = {k.replace("clf__", ""): v for k, v in params.items() if k != "clf__n_estimators"}
    rf = RandomForestClassifier(n_estimators=20, warm_start=True, oob_score=True, bootstrap=True,
                                random_state=SEED, n_jobs=-1, **p)
    ns, errs = [], []
    for n in range(20, params["clf__n_estimators"] + 1, 20):
        rf.set_params(n_estimators=n); rf.fit(Xi, ytr)
        ns.append(n); errs.append(1 - rf.oob_score_)
    return ns, errs


def main():
    out = {}
    for name, ts in SPLITS.items():
        Xtr, Xte, ytr, yte = get_split(ts)
        r = {"split": name, "n_train": len(Xtr), "n_test": len(Xte)}

        base = make_pipe().fit(Xtr, ytr)                       # initial model: library defaults
        r["baseline"] = {"train": metrics(ytr, base.predict_proba(Xtr)[:, 1]),
                         "test": metrics(yte, base.predict_proba(Xte)[:, 1])}

        t0 = time.time()
        search = RandomizedSearchCV(make_pipe(), PARAM_DIST, n_iter=N_ITER, scoring=SCORING, cv=CV,
                                    random_state=SEED, n_jobs=1, refit=True, return_train_score=True)
        search.fit(Xtr, ytr)
        r["search_seconds"] = time.time() - t0
        r["best_params"] = search.best_params_
        r["best_cv_auc"] = search.best_score_
        r["cv_results"] = pd.DataFrame(search.cv_results_)[["params", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]]

        final = search.best_estimator_                           # refit on the full training split
        ptr, pte = final.predict_proba(Xtr)[:, 1], final.predict_proba(Xte)[:, 1]
        r["tuned"] = {"train": metrics(ytr, ptr), "test": metrics(yte, pte)}
        r["y_test"], r["proba_test"], r["proba_train"], r["y_train"] = yte.values, pte, ptr, ytr.values
        r["base_proba_test"] = base.predict_proba(Xte)[:, 1]
        feat_names = FEATURES + [f"{c}_missing" for c in np.array(FEATURES)[final.named_steps["imp"].indicator_.features_]]
        r["importance"] = dict(zip(feat_names, final.named_steps["clf"].feature_importances_))
        r["oob_curve"] = oob_curve(Xtr, ytr, r["best_params"])
        out[name] = r
        print(f"[RF {name}] best CV AUC={r['best_cv_auc']:.4f} test AUC={r['tuned']['test']['roc_auc']:.4f} "
              f"(baseline {r['baseline']['test']['roc_auc']:.4f}) params={r['best_params']}")
    save_results("rf", out)


if __name__ == "__main__":
    main()
