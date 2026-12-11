"""Task 4 - evaluation, comparison tables and performance plots (reads results from random_forest.py / xgboost_model.py)."""
import json, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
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

import random_forest as rfm, xgboost_model as xgm

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "figure.dpi": 110})
COL = {"Random Forest": "#2E7D32", "XGBoost": "#C62828"}
RF, XG = load_results("rf"), load_results("xgb")
MODELS = {"Random Forest": RF, "XGBoost": XG}
MET = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


def clean(p): return {k.split("__")[-1]: (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer, int)) else v)) for k, v in p.items()}


def tables():
    rows, tune = [], []
    for m, R in MODELS.items():
        for s, r in R.items():
            for stage in ("baseline", "tuned"):
                for part in ("train", "test"):
                    rows.append({"model": m, "split": s, "stage": stage, "part": part, **{k: round(r[stage][part][k], 4) for k in MET + ["log_loss"]}})
            tune.append({"model": m, "split": s, "best_cv_auc": round(r["best_cv_auc"], 4), "search_seconds": round(r["search_seconds"], 1),
                         "best_params": json.dumps(clean(r["best_params"]))})
    full = pd.DataFrame(rows); full.to_csv(MET_DIR / "all_metrics.csv", index=False)
    pd.DataFrame(tune).to_csv(MET_DIR / "hyperparameter_tuning_summary.csv", index=False)
    for m, R in MODELS.items():
        for s, r in R.items():
            r["cv_results"].assign(params=lambda d: d.params.map(lambda p: json.dumps(clean(p)))).sort_values("rank_test_score").to_csv(
                MET_DIR / f"tuning_trials_{m.replace(' ', '_')}_{s.replace('/', '-')}.csv", index=False)
    test = full[(full.stage == "tuned") & (full.part == "test")].drop(columns=["stage", "part"])
    test.to_csv(MET_DIR / "test_metrics_tuned.csv", index=False)
    gap = full[full.stage == "tuned"].pivot_table(index=["model", "split"], columns="part", values="roc_auc")
    gap["gap"] = gap["train"] - gap["test"]; gap.round(4).to_csv(MET_DIR / "overfitting_gap_auc.csv")
    return full, test, gap


def bootstrap(n=2000):
    rng = np.random.default_rng(SEED); out = {}
    for s in SPLITS:
        y = RF[s]["y_test"]; a, b = RF[s]["proba_test"], XG[s]["proba_test"]
        da, db, dd = [], [], []
        for _ in range(n):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() == y[i].max(): continue
            x, z = roc_auc_score(y[i], a[i]), roc_auc_score(y[i], b[i]); da.append(x); db.append(z); dd.append(x - z)
        q = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
        out[s] = {"RF_auc_ci": q(da), "XGB_auc_ci": q(db), "RF_minus_XGB_ci": q(dd), "p_rf_better": round(float(np.mean(np.array(dd) > 0)), 3)}
    json.dump(out, open(MET_DIR / "bootstrap_auc_ci.json", "w"), indent=2); return out


def repeated_cv():
    X, y = load_xy(); cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED); out = {}
    rf = rfm.make_pipe(**{k.replace("clf__", ""): v for k, v in RF["80/20"]["best_params"].items()})
    xg = xgm.make_model(**XG["80/20"]["best_params"])
    for n, mdl in (("Random Forest", rf), ("XGBoost", xg)):
        sc = cross_val_score(mdl, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
        out[n] = {"mean_auc": round(sc.mean(), 4), "std": round(sc.std(), 4)}
    json.dump(out, open(MET_DIR / "repeated_cv_full_data.json", "w"), indent=2); return out


def fig_confusion():
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for i, (m, R) in enumerate(MODELS.items()):
        for j, s in enumerate(SPLITS):
            r = R[s]; cm = confusion_matrix(r["y_test"], (r["proba_test"] >= .5).astype(int)); t = r["tuned"]["test"]
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[i, j], xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"])
            axes[i, j].set(title=f"{m}, {s} split\nAcc={t['accuracy']:.3f} Prec={t['precision']:.3f} Rec={t['recall']:.3f} F1={t['f1']:.3f}",
                           xlabel="Predicted class", ylabel="Actual class")
    fig.suptitle("Confusion Matrices on Held-out Test Data (threshold 0.5)", fontsize=13); fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_01_confusion_matrices.png"); plt.close(fig)


def fig_curves():
    for kind, fn, title in (("roc", roc_curve, "ROC Curves"), ("pr", precision_recall_curve, "Precision-Recall Curves")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        for ax, s in zip(axes, SPLITS):
            for m, R in MODELS.items():
                r = R[s]; t = r["tuned"]["test"]
                if kind == "roc":
                    f, tpr, _ = fn(r["y_test"], r["proba_test"]); ax.plot(f, tpr, color=COL[m], lw=2, label=f"{m} (AUC={t['roc_auc']:.3f})")
                else:
                    p, rc, _ = fn(r["y_test"], r["proba_test"]); ax.plot(rc, p, color=COL[m], lw=2, label=f"{m} (AP={t['pr_auc']:.3f})")
            if kind == "roc":
                ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance"); ax.set(xlabel="False positive rate", ylabel="True positive rate")
            else:
                ax.axhline(RF[s]["y_test"].mean(), color="k", ls="--", lw=1, label="Prevalence"); ax.set(xlabel="Recall", ylabel="Precision")
            ax.set_title(f"{title}: {s} split"); ax.legend(loc="lower right" if kind == "roc" else "upper right"); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(FIG_DIR / f"eval_0{2 if kind == 'roc' else 3}_{kind}_curves.png"); plt.close(fig)


def fig_importance():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (m, R) in zip(axes, MODELS.items()):
        imp = pd.Series(R["80/20"]["importance"]).sort_values()
        ax.barh(imp.index, imp.values, color=COL[m]); ax.set(title=f"{m} Feature Importance (80/20 split)", xlabel="Importance (impurity / gain based)", ylabel="Feature")
    fig.tight_layout(); fig.savefig(FIG_DIR / "eval_04_feature_importance.png"); plt.close(fig)


def fig_learning():
    s = "80/20"; c = XG[s]["curves"]; x = np.arange(1, len(c["train_logloss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(x, c["train_logloss"], label="Training", color="#1565C0"); axes[0].plot(x, c["test_logloss"], label="Validation (held-out)", color="#EF6C00")
    axes[0].set(title="XGBoost Log-loss vs Boosting Iteration (80/20)", xlabel="Boosting iteration", ylabel="Log-loss"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(x, c["train_auc"], label="Training", color="#1565C0"); axes[1].plot(x, c["test_auc"], label="Validation (held-out)", color="#EF6C00")
    axes[1].set(title="XGBoost AUC vs Boosting Iteration (80/20)", xlabel="Boosting iteration", ylabel="ROC-AUC"); axes[1].legend(); axes[1].grid(alpha=.3)
    ns, errs = RF[s]["oob_curve"]; axes[2].plot(ns, errs, color=COL["Random Forest"])
    axes[2].set(title="Random Forest OOB Error vs Number of Trees (80/20)", xlabel="Number of trees", ylabel="Out-of-bag error rate"); axes[2].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "eval_05_learning_curves.png"); plt.close(fig)


def fig_summary(test):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    rows = []
    for m, R in MODELS.items():
        for s, r in R.items():
            rows.append({"model": m, "split": s, "Baseline": r["baseline"]["test"]["roc_auc"], "Tuned": r["tuned"]["test"]["roc_auc"]})
    d = pd.DataFrame(rows); d["label"] = d.model + "\n" + d.split; x = np.arange(len(d)); w = .38
    axes[0].bar(x - w / 2, d.Baseline, w, label="Default parameters", color="#90A4AE"); axes[0].bar(x + w / 2, d.Tuned, w, label="Tuned parameters", color="#37474F")
    for i, (b, t) in enumerate(zip(d.Baseline, d.Tuned)):
        axes[0].text(i - w / 2, b + .003, f"{b:.3f}", ha="center", fontsize=9); axes[0].text(i + w / 2, t + .003, f"{t:.3f}", ha="center", fontsize=9)
    axes[0].set_xticks(x); axes[0].set_xticklabels(d.label); axes[0].set(title="Effect of Hyperparameter Tuning on Test ROC-AUC", ylabel="Test ROC-AUC", ylim=(.7, .88)); axes[0].legend(loc="upper left")
    lab = []; tr, te = [], []
    for m, R in MODELS.items():
        for s, r in R.items(): lab.append(f"{m}\n{s}"); tr.append(r["tuned"]["train"]["roc_auc"]); te.append(r["tuned"]["test"]["roc_auc"])
    x = np.arange(len(lab)); axes[1].bar(x - w / 2, tr, w, label="Train", color="#1565C0"); axes[1].bar(x + w / 2, te, w, label="Test", color="#EF6C00")
    for i, (a, b) in enumerate(zip(tr, te)):
        axes[1].text(i - w / 2, a + .003, f"{a:.3f}", ha="center", fontsize=9); axes[1].text(i + w / 2, b + .003, f"{b:.3f}", ha="center", fontsize=9)
    axes[1].set_xticks(x); axes[1].set_xticklabels(lab); axes[1].set(title="Train vs Test ROC-AUC (Overfitting Check)", ylabel="ROC-AUC", ylim=(.7, 1.0)); axes[1].legend(loc="upper left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "eval_06_tuning_and_overfitting.png"); plt.close(fig)


def main():
    full, test, gap = tables()
    print("\nTUNED TEST METRICS\n", test.to_string(index=False)); print("\nOVERFITTING GAP (AUC)\n", gap.round(4))
    fig_confusion(); fig_curves(); fig_importance(); fig_learning(); fig_summary(test)
    print("\nBOOTSTRAP", json.dumps(bootstrap(), indent=1)); print("\nREPEATED CV", repeated_cv())
    for m, R in MODELS.items(): print(m, {k: round(v, 3) for k, v in sorted(R["80/20"]["importance"].items(), key=lambda t: -t[1])[:5]})
    print("\nBASELINE vs TUNED test\n", full[full.part == "test"].pivot_table(index=["model", "split"], columns="stage", values=["roc_auc", "f1"]).round(4))


if __name__ == "__main__":
    main()
