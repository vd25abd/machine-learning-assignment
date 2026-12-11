# ChatGPT-generated EDA script, captured verbatim from the ChatGPT web UI (prompt P2, 2nd attempt after the
# first code block was found to be incomplete). Only change: duplicate blank lines collapsed; no logic edited.
# ============================================================
# COMPLETE EXPLORATORY DATA ANALYSIS (EDA)
# Dataset: MLNN_data_model_ready.csv
#
# Analyses:
# 1. Dataset overview
# 2. Class imbalance (counts and percentages)
# 3. Numerical feature distributions
# 4. Categorical feature distributions
# 5. Skewness analysis
# 6. Outlier detection using IQR
# 7. Correlation matrix and heatmap
# 8. Feature-to-target relationships
#
# Outputs:
# - PNG plots saved in EDA_Plots/
# - EDA_Summary_Report.xlsx
# ============================================================
# =========================
# 1. IMPORT LIBRARIES
# =========================
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
# =========================
# 2. LOAD DATASET
# =========================
FILE_PATH = "MLNN_data_model_ready.csv"
OUTPUT_DIR = "EDA_Plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)
df = pd.read_csv(FILE_PATH)
print("\n========== DATASET OVERVIEW ==========")
print("\nFirst five rows:")
print(df.head())
print("\nDataset shape:")
print(df.shape)
print("\nColumn names:")
print(df.columns.tolist())
print("\nData types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum())
print("\nDuplicate rows:")
print(df.duplicated().sum())
TARGET = "Outcome"  # CORRECTION (human): ChatGPT P1 output names this column "Outcome"; original line crashed
if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' was not found. "
        f"Available columns: {df.columns.tolist()}"
    )
# =========================
# 3. IDENTIFY FEATURE TYPES
# =========================
# Separate predictors and target
X = df.drop(columns=[TARGET])
y = df[TARGET]
# Identify numerical and categorical predictors
numerical_cols = X.select_dtypes(
    include=[np.number]
).columns.tolist()
categorical_cols = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()
print("\nNumerical columns:")
print(numerical_cols)
print("\nCategorical columns:")
print(categorical_cols)
print("\nTarget distribution:")
print(y.value_counts(dropna=False))
# =========================
# 4. CLASS IMBALANCE ANALYSIS
# =========================
print("\n========== CLASS IMBALANCE ==========")
class_counts = y.value_counts().sort_index()
class_percentages = (
    y.value_counts(normalize=True).sort_index() * 100
)
class_distribution = pd.DataFrame({
    "Class": class_counts.index,
    "Count": class_counts.values,
    "Percentage": class_percentages.values
})
print(class_distribution)
# Plot class counts
plt.figure(figsize=(8, 5))
ax = sns.countplot(
    x=y,
    order=sorted(y.dropna().unique()),
    hue=y,
    palette="Set2",
    legend=False
)
plt.title("Class Distribution", fontsize=15)
plt.xlabel("Outcome Class")
plt.ylabel("Number of Records")
for container in ax.containers:
    ax.bar_label(container)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "01_class_distribution.png"),
    dpi=300
)
plt.show()
plt.close()
# Plot class percentages
plt.figure(figsize=(7, 7))
plt.pie(
    class_counts.values,
    labels=class_counts.index,
    autopct="%1.1f%%",
    startangle=90,
    colors=sns.color_palette("Set2")
)
plt.title("Class Distribution Percentage", fontsize=15)
plt.ylabel("")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "02_class_percentage.png"),
    dpi=300
)
plt.show()
plt.close()
# =========================
# 5. NUMERICAL FEATURE ANALYSIS
# =========================
print("\n========== NUMERICAL SUMMARY ==========")
numerical_summary = df[numerical_cols].describe().T
print(numerical_summary)
# Plot histograms for numerical features
if numerical_cols:
    df[numerical_cols].hist(
        figsize=(16, 12),
        bins=25,
        edgecolor="black"
    )
    plt.suptitle(
        "Numerical Feature Distributions",
        fontsize=18,
        y=1.02
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "03_numerical_distributions.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()
# Individual KDE plots
for col in numerical_cols:
    plt.figure(figsize=(8, 5))
    sns.histplot(
        data=df,
        x=col,
        kde=True,
        bins=25,
        color="steelblue"
    )
    plt.title(f"Distribution of {col}", fontsize=14)
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.legend(["Density curve", "Frequency"])
    plt.tight_layout()
    filename = (
        "distribution_"
        + col.replace("/", "_").replace(" ", "_")
        + ".png"
    )
    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=300
    )
    plt.show()
    plt.close()
# =========================
# 6. CATEGORICAL FEATURE ANALYSIS
# =========================
print("\n========== CATEGORICAL ANALYSIS ==========")
categorical_summary = {}
if categorical_cols:
    for col in categorical_cols:
        print(f"\nValue counts for {col}:")
        counts = df[col].value_counts(dropna=False)
        print(counts)
        categorical_summary[col] = counts
        plt.figure(figsize=(9, 5))
        ax = sns.countplot(
            data=df,
            x=col,
            hue=col,
            order=df[col].value_counts().index,
            palette="Set2",
            legend=False
        )
        plt.title(
            f"Categorical Distribution: {col}",
            fontsize=14
        )
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        for container in ax.containers:
            ax.bar_label(container)
        plt.tight_layout()
        filename = (
            "categorical_"
            + col.replace("/", "_").replace(" ", "_")
            + ".png"
        )
        plt.savefig(
            os.path.join(OUTPUT_DIR, filename),
            dpi=300,
            bbox_inches="tight"
        )
        plt.show()
        plt.close()
else:
    print(
        "No categorical predictor columns were found. "
        "All predictor columns are numerical."
    )
# =========================
# 7. DISCRETE FEATURE ANALYSIS
# =========================
# Pregnancies is a count variable, so a count plot is useful.
if "Pregnancies" in df.columns:
    plt.figure(figsize=(10, 5))
    ax = sns.countplot(
        data=df,
        x="Pregnancies",
        color="cornflowerblue"
    )
    plt.title("Distribution of Number of Pregnancies", fontsize=14)
    plt.xlabel("Number of Pregnancies")
    plt.ylabel("Number of Records")
    for container in ax.containers:
        ax.bar_label(container)
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "04_pregnancy_distribution.png"
        ),
        dpi=300
    )
    plt.show()
    plt.close()
# =========================
# 8. SKEWNESS ANALYSIS
# =========================
print("\n========== SKEWNESS ANALYSIS ==========")
skewness = df[numerical_cols].skew().sort_values(
    ascending=False
)
print(skewness)
skewness_df = skewness.reset_index()
skewness_df.columns = [
    "Feature",
    "Skewness"
]
# Plot skewness
plt.figure(figsize=(11, 6))
sns.barplot(
    data=skewness_df,
    x="Skewness",
    y="Feature",
    hue="Feature",
    palette="coolwarm",
    legend=False
)
plt.axvline(
    0,
    color="black",
    linestyle="--",
    label="Zero skewness"
)
plt.title("Skewness of Numerical Features", fontsize=15)
plt.xlabel("Skewness Value")
plt.ylabel("Feature")
plt.legend()
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "05_skewness.png"),
    dpi=300
)
plt.show()
plt.close()
# =========================
# 9. OUTLIER DETECTION USING IQR
# =========================
print("\n========== OUTLIER ANALYSIS ==========")
outlier_results = []
for col in numerical_cols:
    series = df[col].dropna()
    if series.empty:
        continue
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = series[
        (series < lower_bound) |
        (series > upper_bound)
    ]
    outlier_count = len(outliers)
    outlier_percentage = (
        outlier_count / len(series) * 100
    )
    outlier_results.append({
        "Feature": col,
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "Lower Bound": lower_bound,
        "Upper Bound": upper_bound,
        "Outlier Count": outlier_count,
        "Outlier Percentage": outlier_percentage
    })
    print(f"\nFeature: {col}")
    print(f"Lower Bound: {lower_bound:.3f}")
    print(f"Upper Bound: {upper_bound:.3f}")
    print(f"Outlier Count: {outlier_count}")
    print(f"Outlier Percentage: {outlier_percentage:.2f}%")
outlier_df = pd.DataFrame(outlier_results)
# Boxplots for all numerical features
if numerical_cols:
    n_cols = 3
    n_rows = int(np.ceil(len(numerical_cols) / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16, 5 * n_rows)
    )
    axes = np.array(axes).reshape(-1)
    for i, col in enumerate(numerical_cols):
        sns.boxplot(
            y=df[col],
            ax=axes[i],
            color="lightblue"
        )
        axes[i].set_title(
            f"Outlier Detection: {col}"
        )
        axes[i].set_xlabel("")
        axes[i].set_ylabel(col)
    for j in range(len(numerical_cols), len(axes)):
        axes[j].set_visible(False)
    plt.suptitle(
        "Boxplots of Numerical Features",
        fontsize=17
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "06_outlier_boxplots.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()
# =========================
# 10. CORRELATION MATRIX
# =========================
print("\n========== CORRELATION MATRIX ==========")
correlation_matrix = df[
    numerical_cols + [TARGET]
].corr(method="pearson")
print(correlation_matrix)
plt.figure(figsize=(12, 9))
sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    square=True,
    cbar_kws={"label": "Pearson Correlation"}
)
plt.title("Correlation Matrix Heatmap", fontsize=16)
plt.tight_layout()
plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "07_correlation_heatmap.png"
    ),
    dpi=300
)
plt.show()
plt.close()
# =========================
# 11. FEATURE-TO-TARGET RELATIONSHIPS
# =========================
print("\n========== FEATURE-TARGET CORRELATIONS ==========")
target_correlations = (
    df[numerical_cols + [TARGET]]
    .corr()[TARGET]
    .drop(TARGET)
    .sort_values(ascending=False)
)
print(target_correlations)
target_corr_df = target_correlations.reset_index()
target_corr_df.columns = [
    "Feature",
    "Correlation with Outcome"
]
# Plot feature-target correlations
plt.figure(figsize=(11, 6))
sns.barplot(
    data=target_corr_df,
    x="Correlation with Outcome",
    y="Feature",
    hue="Feature",
    palette="viridis",
    legend=False
)
plt.axvline(
    0,
    color="black",
    linestyle="--"
)
plt.title(
    "Feature Correlation with Diabetes Outcome",
    fontsize=15
)
plt.xlabel("Pearson Correlation with Outcome")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "08_feature_target_correlation.png"
    ),
    dpi=300
)
plt.show()
plt.close()
# =========================
# 12. FEATURE MEANS BY TARGET CLASS
# =========================
print("\n========== FEATURE MEANS BY OUTCOME ==========")
means_by_target = df.groupby(TARGET)[
    numerical_cols
].mean().T
print(means_by_target)
means_by_target.plot(
    kind="bar",
    figsize=(14, 7),
    width=0.8
)
plt.title(
    "Average Feature Values by Diabetes Outcome",
    fontsize=16
)
plt.xlabel("Feature")
plt.ylabel("Mean Value")
plt.xticks(rotation=45, ha="right")
plt.legend(
    title="Outcome",
    labels=["No Diabetes (0)", "Diabetes (1)"]
)
plt.tight_layout()
plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "09_feature_means_by_target.png"
    ),
    dpi=300
)
plt.show()
plt.close()
# =========================
# 13. FEATURE DISTRIBUTIONS BY TARGET
# =========================
for col in numerical_cols:
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=df,
        x=TARGET,
        y=col,
        hue=TARGET,
        palette="Set2",
        legend=False
    )
    plt.title(
        f"{col} by Diabetes Outcome",
        fontsize=14
    )
    plt.xlabel("Diabetes Outcome (0 = No, 1 = Yes)")
    plt.ylabel(col)
    plt.legend(
        title="Outcome",
        labels=["No Diabetes (0)", "Diabetes (1)"]
    )
    plt.tight_layout()
    filename = (
        "target_boxplot_"
        + col.replace("/", "_").replace(" ", "_")
        + ".png"
    )
    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=300
    )
    plt.show()
    plt.close()
# =========================
# 14. PAIRPLOT
# =========================
# Pairplot can be computationally expensive for large datasets.
# This plot uses a sample of at most 500 rows.
pairplot_cols = numerical_cols + [TARGET]
pairplot_data = df[pairplot_cols].dropna()
if len(pairplot_data) > 500:
    pairplot_data = pairplot_data.sample(
        n=500,
        random_state=42
    )
if len(pairplot_data) > 0:
    pair_plot = sns.pairplot(
        pairplot_data,
        hue=TARGET,
        diag_kind="hist",
        corner=True,
        plot_kws={"alpha": 0.6, "s": 25}
    )
    pair_plot.fig.suptitle(
        "Pairplot of Numerical Features by Outcome",
        y=1.02,
        fontsize=16
    )
    pair_plot.savefig(
        os.path.join(
            OUTPUT_DIR,
            "10_pairplot.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()
# =========================
# 15. SAVE EDA RESULTS TO EXCEL
# =========================
print("\n========== SAVING EDA REPORT ==========")
report_path = "EDA_Summary_Report.xlsx"
with pd.ExcelWriter(
    report_path,
    engine="openpyxl"
) as writer:
    # Dataset overview
    overview = pd.DataFrame({
        "Metric": [
            "Number of Rows",
            "Number of Columns",
            "Duplicate Rows"
        ],
        "Value": [
            df.shape[0],
            df.shape[1],
            df.duplicated().sum()
        ]
    })
    overview.to_excel(
        writer,
        sheet_name="Dataset_Overview",
        index=False
    )
    # Missing values
    missing_df = pd.DataFrame({
        "Feature": df.columns,
        "Missing Count": df.isnull().sum().values,
        "Missing Percentage": (
            df.isnull().mean().values * 100
        )
    })
    missing_df.to_excel(
        writer,
        sheet_name="Missing_Values",
        index=False
    )
    # Class distribution
    class_distribution.to_excel(
        writer,
        sheet_name="Class_Distribution",
        index=False
    )
    # Numerical summary
    numerical_summary.to_excel(
        writer,
        sheet_name="Numerical_Summary"
    )
    # Skewness
    skewness_df.to_excel(
        writer,
        sheet_name="Skewness",
        index=False
    )
    # Outlier analysis
    outlier_df.to_excel(
        writer,
        sheet_name="Outlier_Analysis",
        index=False
    )
    # Correlation matrix
    correlation_matrix.to_excel(
        writer,
        sheet_name="Correlation_Matrix"
    )
    # Feature-target relationships
    target_corr_df.to_excel(
        writer,
        sheet_name="Target_Correlations",
        index=False
    )
    # Feature means by outcome
    means_by_target.to_excel(
        writer,
        sheet_name="Means_By_Outcome"
    )
    # Categorical summaries
    if categorical_summary:
        for col, counts in categorical_summary.items():
            sheet_name = (
                "Cat_" + col.replace("/", "_")[:25]
            )
            counts.rename("Count").to_frame().to_excel(
                writer,
                sheet_name=sheet_name
            )
# =========================
# 16. FINAL OUTPUT
# =========================
print("\n======================================")
print("EDA ANALYSIS COMPLETED SUCCESSFULLY")
print("======================================")
print(f"\nPlots saved in folder: {OUTPUT_DIR}")
print(f"Excel report saved as: {report_path}")
print("\nGenerated plot files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(filename)
print("\nEDA script finished.")
