# ChatGPT-generated Random Forest script, captured verbatim from the ChatGPT web UI (prompt P3).
# Only change: duplicate blank lines collapsed; no logic edited.
# ============================================================
# RANDOM FOREST CLASSIFICATION
# Dataset: MLNN_data_model_ready.csv
# Target: Outcome
#
# Train-test splits:
#   1. Stratified 80/20
#   2. Stratified 70/30
#
# Includes:
#   - Initial Random Forest model
#   - Hyperparameter tuning
#   - Final model training
#   - Predictions
#   - Model evaluation
#   - Feature importance
#   - Saving models and results
# ============================================================
# =========================
# 1. IMPORT LIBRARIES
# =========================
import os
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
warnings.filterwarnings("ignore")
# =========================
# 2. CONFIGURATION
# =========================
FILE_PATH = "MLNN_data_model_ready.csv"
TARGET = "Outcome"
RANDOM_STATE = 42
OUTPUT_DIR = "Random_Forest_Results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
# Number of randomized hyperparameter combinations
N_ITER = 40
# Number of cross-validation folds
CV_FOLDS = 5
# =========================
# 3. LOAD DATASET
# =========================
print("\n======================================")
print("RANDOM FOREST CLASSIFICATION")
print("======================================")
df = pd.read_csv(FILE_PATH)
print("\nFirst five rows:")
print(df.head())
print("\nDataset shape:")
print(df.shape)
print("\nColumn names:")
print(df.columns.tolist())
if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' was not found. "
        f"Available columns: {df.columns.tolist()}"
    )
# =========================
# 4. DATA PREPARATION
# =========================
# Remove rows where target is missing
df = df.dropna(subset=[TARGET]).copy()
# Separate predictors and target
X = df.drop(columns=[TARGET])
y = df[TARGET]
# Check that target contains two classes
if y.nunique() != 2:
    raise ValueError(
        "This script expects a binary classification target. "
        f"Found target values: {sorted(y.unique().tolist())}"
    )
# Ensure target is encoded as 0 and 1
try:
    y = pd.to_numeric(y, errors="raise").astype(int)
except (ValueError, TypeError):
    raise ValueError(
        "The Outcome column must be encoded numerically as 0 and 1."
    )
if set(y.unique()) != {0, 1}:
    raise ValueError(
        "The Outcome column must contain exactly 0 and 1. "
        f"Found: {sorted(y.unique().tolist())}"
    )
# Random Forest in this script uses numerical predictors.
# Convert predictors to numeric and treat invalid entries as missing.
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")
# Remove columns that contain no usable values
empty_cols = X.columns[X.isna().all()].tolist()
if empty_cols:
    print("\nRemoving columns containing only missing values:")
    print(empty_cols)
    X = X.drop(columns=empty_cols)
if X.shape[1] == 0:
    raise ValueError("No usable predictor columns remain.")
# Display dataset information
print("\nPredictor columns:")
print(X.columns.tolist())
print("\nTarget distribution:")
print(y.value_counts().sort_index())
print("\nTarget percentages:")
print((y.value_counts(normalize=True).sort_index() * 100).round(2))
print("\nMissing values in predictors:")
print(X.isnull().sum())
# =========================
# 5. DEFINE INITIAL MODEL
# =========================
# Median imputation is fitted only on training data.
# The Random Forest is also fitted within the pipeline.
initial_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )
])
# =========================
# 6. HYPERPARAMETER SEARCH SPACE
# =========================
param_distributions = {
    # Number of decision trees
    "classifier__n_estimators": [
        100, 200, 300, 500
    ],
    # Maximum depth of each tree
    "classifier__max_depth": [
        None, 5, 10, 15, 20, 30
    ],
    # Minimum samples required to split a node
    "classifier__min_samples_split": [
        2, 5, 10, 15
    ],
    # Minimum samples required in a leaf node
    "classifier__min_samples_leaf": [
        1, 2, 4, 6
    ],
    # Number of features considered at each split
    "classifier__max_features": [
        "sqrt", "log2", None
    ],
    # Class imbalance handling
    "classifier__class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ]
}
# =========================
# 7. EVALUATION FUNCTION
# =========================
def evaluate_model(model, X_test, y_test, model_name):
    predictions = model.predict(X_test)
    # Probability of positive class
    probabilities = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )
    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )
    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )
    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )
    print(f"\n========== {model_name} ==========")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )
    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    }, predictions, probabilities
# =========================
# 8. RUN BOTH TRAIN-TEST SPLITS
# =========================
split_results = []
all_predictions = {}
for train_size, test_size, split_name in [
    (0.80, 0.20, "80_20"),
    (0.70, 0.30, "70_30")
]:
    print("\n\n======================================")
    print(f"STRATIFIED {split_name} TRAIN-TEST SPLIT")
    print("======================================")
    # ------------------------------------
    # 8.1 STRATIFIED TRAIN-TEST SPLIT
    # ------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=train_size,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y
    )
    print("\nTraining set shape:", X_train.shape)
    print("Testing set shape:", X_test.shape)
    print("\nTraining target distribution:")
    print(
        y_train.value_counts(normalize=True).sort_index() * 100
    )
    print("\nTesting target distribution:")
    print(
        y_test.value_counts(normalize=True).sort_index() * 100
    )
    # ------------------------------------
    # 8.2 INITIAL RANDOM FOREST MODEL
    # ------------------------------------
    print("\nTraining initial Random Forest model...")
    initial_model = initial_pipeline
    initial_model.fit(
        X_train,
        y_train
    )
    initial_metrics, initial_predictions, initial_probabilities = (
        evaluate_model(
            initial_model,
            X_test,
            y_test,
            f"Initial Random Forest ({split_name})"
        )
    )
    split_results.append({
        "Split": split_name,
        **initial_metrics
    })
    # ------------------------------------
    # 8.3 STRATIFIED CROSS-VALIDATION
    # ------------------------------------
    cv_strategy = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )
    # ------------------------------------
    # 8.4 HYPERPARAMETER TUNING
    # ------------------------------------
    print("\nStarting RandomizedSearchCV...")
    print("This process may take some time.")
    search = RandomizedSearchCV(
        estimator=initial_pipeline,
        param_distributions=param_distributions,
        n_iter=N_ITER,
        scoring="roc_auc",
        cv=cv_strategy,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        refit=True,
        return_train_score=True
    )
    search.fit(
        X_train,
        y_train
    )
    print("\nBest hyperparameters:")
    print(search.best_params_)
    print("\nBest cross-validation ROC-AUC:")
    print(round(search.best_score_, 4))
    # ------------------------------------
    # 8.5 FINAL MODEL TRAINING
    # ------------------------------------
    print("\nTraining final tuned Random Forest model...")
    # RandomizedSearchCV with refit=True has already
    # retrained the best pipeline on the full training set.
    final_model = search.best_estimator_
    # Save final model
    model_path = os.path.join(
        OUTPUT_DIR,
        f"random_forest_{split_name}.joblib"
    )
    joblib.dump(
        final_model,
        model_path
    )
    print(f"\nFinal model saved: {model_path}")
    # ------------------------------------
    # 8.6 FINAL MODEL PREDICTIONS
    # ------------------------------------
    final_metrics, final_predictions, final_probabilities = (
        evaluate_model(
            final_model,
            X_test,
            y_test,
            f"Tuned Random Forest ({split_name})"
        )
    )
    split_results.append({
        "Split": split_name,
        **final_metrics
    })
    # ------------------------------------
    # 8.7 SAVE TEST PREDICTIONS
    # ------------------------------------
    prediction_df = pd.DataFrame({
        "Actual_Outcome": y_test.values,
        "Predicted_Outcome": final_predictions,
        "Probability_Outcome_1": final_probabilities
    }, index=y_test.index)
    prediction_df.index.name = "Original_Row_Index"
    prediction_path = os.path.join(
        OUTPUT_DIR,
        f"predictions_{split_name}.csv"
    )
    prediction_df.to_csv(
        prediction_path,
        index=True
    )
    print(f"\nPredictions saved: {prediction_path}")
    all_predictions[split_name] = prediction_df
    # ------------------------------------
    # 8.8 SAVE BEST HYPERPARAMETERS
    # ------------------------------------
    best_params_df = pd.DataFrame(
        list(search.best_params_.items()),
        columns=["Hyperparameter", "Best Value"]
    )
    params_path = os.path.join(
        OUTPUT_DIR,
        f"best_parameters_{split_name}.csv"
    )
    best_params_df.to_csv(
        params_path,
        index=False
    )
    # ------------------------------------
    # 8.9 SAVE FEATURE IMPORTANCE
    # ------------------------------------
    trained_rf = final_model.named_steps["classifier"]
    feature_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": trained_rf.feature_importances_
    })
    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    )
    print("\nFeature Importance:")
    print(feature_importance)
    importance_path = os.path.join(
        OUTPUT_DIR,
        f"feature_importance_{split_name}.csv"
    )
    feature_importance.to_csv(
        importance_path,
        index=False
    )
    # ------------------------------------
    # 8.10 SAVE FEATURE IMPORTANCE PLOT
    # ------------------------------------
    import matplotlib.pyplot as plt
    import seaborn as sns
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=feature_importance,
        x="Importance",
        y="Feature",
        hue="Feature",
        palette="viridis",
        legend=False
    )
    plt.title(
        f"Random Forest Feature Importance ({split_name})",
        fontsize=15
    )
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"feature_importance_{split_name}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()
    # ------------------------------------
    # 8.11 SAVE CONFUSION MATRIX PLOT
    # ------------------------------------
    cm = confusion_matrix(
        y_test,
        final_predictions
    )
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Diabetes (0)", "Diabetes (1)"],
        yticklabels=["No Diabetes (0)", "Diabetes (1)"]
    )
    plt.title(
        f"Confusion Matrix ({split_name})",
        fontsize=14
    )
    plt.xlabel("Predicted Outcome")
    plt.ylabel("Actual Outcome")
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"confusion_matrix_{split_name}.png"
        ),
        dpi=300
    )
    plt.show()
    plt.close()
# =========================
# 9. COMPARE MODEL RESULTS
# =========================
print("\n\n======================================")
print("MODEL PERFORMANCE COMPARISON")
print("======================================")
results_df = pd.DataFrame(split_results)
print(results_df)
results_path = os.path.join(
    OUTPUT_DIR,
    "model_performance_comparison.csv"
)
results_df.to_csv(
    results_path,
    index=False
)
# =========================
# 10. SAVE ALL RESULTS TO EXCEL
# =========================
excel_path = os.path.join(
    OUTPUT_DIR,
    "Random_Forest_Complete_Results.xlsx"
)
with pd.ExcelWriter(
    excel_path,
    engine="openpyxl"
) as writer:
    results_df.to_excel(
        writer,
        sheet_name="Model_Performance",
        index=False
    )
    for split_name, prediction_df in all_predictions.items():
        prediction_df.to_excel(
            writer,
            sheet_name=f"Predictions_{split_name}",
            index=True
        )
# =========================
# 11. FINAL SUMMARY
# =========================
print("\n======================================")
print("RANDOM FOREST ANALYSIS COMPLETED")
print("======================================")
print("\nResults folder:")
print(OUTPUT_DIR)
print("\nSaved files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(filename)
print("\nFinal performance comparison:")
print(results_df)
print("\nScript completed successfully.")
