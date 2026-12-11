"""Task 2 - exploratory data analysis on the processed dataset."""
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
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


plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11, "figure.dpi": 110})
LAB = {0: "Negative", 1: "Positive"}


def main():
    df = pd.read_csv(PROCESSED)
    df["Label"] = df[TARGET].map(LAB)
    res = {}

    # 2.1 class balance
    vc = df[TARGET].value_counts().sort_index()
    res["class_counts"] = {LAB[k]: int(v) for k, v in vc.items()}
    res["class_pct"] = {LAB[k]: round(v / len(df) * 100, 2) for k, v in vc.items()}
    res["imbalance_ratio"] = round(vc[0] / vc[1], 3)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.countplot(x="Label", data=df, order=["Negative", "Positive"], palette=PALETTE, hue="Label", legend=False, ax=ax)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())} ({p.get_height()/len(df)*100:.1f}%)", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    ax.set(title="Target Class Distribution (Diabetes Outcome)", xlabel="Outcome class", ylabel="Number of patients", ylim=(0, vc.max() * 1.15))
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_01_target_distribution.png"); plt.close(fig)

    # 2.2 distributions + skew
    res["skewness"] = df[FEATURES].skew().round(3).to_dict()
    res["summary"] = df[FEATURES].describe().round(3).to_dict()
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, c in zip(axes.ravel(), FEATURES):
        sns.histplot(data=df, x=c, hue="Label", bins=25, kde=True, stat="density", common_norm=False,
                     palette=PALETTE, hue_order=["Negative", "Positive"], ax=ax)
        ax.set(title=f"{c} (skew={df[c].skew():.2f})", xlabel=c, ylabel="Density")
        if ax is not axes.ravel()[0]:
            leg = ax.get_legend()
            if leg: leg.remove()
    fig.suptitle("Feature Distributions by Outcome Class (missing values excluded)", fontsize=14)
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_02_feature_distributions.png"); plt.close(fig)

    # outliers via IQR
    out = {}
    for c in FEATURES:
        q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
        out[c] = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    res["iqr_outliers"] = out
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, c in zip(axes.ravel(), FEATURES):
        sns.boxplot(data=df, x="Label", y=c, order=["Negative", "Positive"], palette=PALETTE, hue="Label", legend=False, ax=ax)
        ax.set(title=f"{c}: {out[c]} IQR outliers", xlabel="Outcome class", ylabel=c)
    fig.suptitle("Boxplots for Outlier Detection and Class Separation", fontsize=14)
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_03_boxplots_outliers.png"); plt.close(fig)

    # 2.3 correlation
    corr = df[FEATURES + [TARGET]].corr(method="pearson")
    corr.round(3).to_csv(MET_DIR / "correlation_matrix.csv")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True,
                cbar_kws={"label": "Pearson correlation"}, ax=ax)
    ax.set_title("Correlation Heatmap (pairwise-complete observations)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_04_correlation_heatmap.png"); plt.close(fig)
    pairs = [(a, b, round(corr.loc[a, b], 3)) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:] if abs(corr.loc[a, b]) >= 0.4]
    res["strong_feature_pairs_abs_r_ge_0.4"] = pairs
    res["target_correlation"] = corr[TARGET].drop(TARGET).round(3).sort_values(ascending=False).to_dict()
    # VIF on median-filled data
    X = df[FEATURES].fillna(df[FEATURES].median())
    from sklearn.linear_model import LinearRegression
    vif = {}
    for c in FEATURES:
        r2 = LinearRegression().fit(X.drop(columns=c), X[c]).score(X.drop(columns=c), X[c])
        vif[c] = round(1 / (1 - r2), 2)
    res["vif"] = vif

    # 2.4 feature vs target: mean comparison + Mann-Whitney + density of key features
    tests = {}
    for c in FEATURES:
        a = df.loc[df[TARGET] == 0, c].dropna(); b = df.loc[df[TARGET] == 1, c].dropna()
        u = stats.mannwhitneyu(a, b)
        tests[c] = {"mean_neg": round(a.mean(), 2), "mean_pos": round(b.mean(), 2), "mannwhitney_p": float(f"{u.pvalue:.3g}")}
    res["feature_vs_target_tests"] = tests
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, c in zip(axes, ["Glucose", "BMI", "Age"]):
        sns.violinplot(data=df, x="Label", y=c, order=["Negative", "Positive"], palette=PALETTE, hue="Label",
                       inner="quartile", legend=False, ax=ax)
        ax.set(title=f"{c} by Outcome (Mann-Whitney p={tests[c]['mannwhitney_p']:.1e})", xlabel="Outcome class", ylabel=c)
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_05_feature_vs_target.png"); plt.close(fig)

    # missingness plot
    miss = df[FEATURES].isna().mean().mul(100).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=miss.values, y=miss.index, color="#8172B2", ax=ax)
    for i, v in enumerate(miss.values): ax.text(v + .5, i, f"{v:.1f}%", va="center")
    ax.set(title="Missing Values per Feature After Cleaning", xlabel="Missing (%)", ylabel="Feature", xlim=(0, miss.max() * 1.15))
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_06_missingness.png"); plt.close(fig)

    (MET_DIR / "eda_results.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: res[k] for k in ["class_counts", "class_pct", "imbalance_ratio", "skewness", "iqr_outliers",
                                          "strong_feature_pairs_abs_r_ge_0.4", "target_correlation", "vif"]}, indent=1))
    print(pd.DataFrame(tests).T)


if __name__ == "__main__":
    main()
