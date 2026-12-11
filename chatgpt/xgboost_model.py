# ChatGPT-generated XGBoost script, captured verbatim from the ChatGPT web UI (prompt P4).
# Only change: duplicate blank lines collapsed; no logic edited.
# ============================================================
# XGBOOST CLASSIFICATION
# Dataset: MLNN_data_model_ready.csv
# Target: Outcome
#
# Train-test splits:
#   1. Stratified 80/20
#   2. Stratified 70/30
#
# Includes:
#   - Initial XGBoost model
#   - Hyperparameter tuning with RandomizedSearchCV
#   - Stratified cross-validation
#   - Final model training
#   - Test-set predictions
#   - Model evaluation
#   - Feature importance
#   - Saving models, predictions, plots, and reports
# ============================================================
# =========================
# 1. IMPORT LIBRARIES
# =========================
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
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
sns.set_theme(style="whitegrid")
# =========================
# 2. CONFIGURATION
# =========================
FILE_PATH = "MLNN_data_model_ready.csv"
TARGET = "Outcome"
RANDOM_STATE = 42
OUTPUT_DIR = "XGBoost_Results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
# Number of randomized hyperparameter combinations
N_ITER = 40
# Number of cross-validation folds
CV_FOLDS = 5
# =========================
# 3. LOAD DATASET
# =========================
print("\n======================================")
print("XGBOOST CLASSIFICATION")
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
# Remove rows with missing target values
df = df.dropna(subset=[TARGET]).copy()
# Separate predictors and target
X = df.drop(columns=[TARGET])
y = df[TARGET]
# Convert target to numeric
y = pd.to_numeric(y, errors="raise").astype(int)
# Ensure binary classification target
if set(y.unique()) != {0, 1}:
    raise ValueError(
        "The Outcome column must contain exactly 0 and 1. "
        f"Found: {sorted(y.unique().tolist())}"
    )
# Convert predictor columns to numeric
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")
# Remove columns containing only missing values
empty_cols = X.columns[X.isna().all()].tolist()
if empty_cols:
    print("\nRemoving columns containing only missing values:")
    print(empty_cols)
    X = X.drop(columns=empty_cols)
if X.shape[1] == 0:
    raise ValueError("No usable predictor columns remain.")
print("\nPredictor columns:")
print(X.columns.tolist())
print("\nTarget distribution:")
print(y.value_counts().sort_index())
print("\nTarget percentages:")
print(
    (y.value_counts(normalize=True).sort_index() * 100).round(2)
)
print("\nMissing values in predictors:")
print(X.isnull().sum())
# =========================
# 5. INITIAL XGBOOST MODEL
# =========================
# Median imputation is fitted only on training data.
# This prevents information leakage from the test set.
initial_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "classifier",
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            n_jobs=1
        )
    )
])
# =========================
# 6. HYPERPARAMETER SEARCH SPACE
# =========================
param_distributions = {
    # Number of boosting rounds / trees
    "classifier__n_estimators": [
        100, 200, 300, 500
    ],
    # Maximum depth of each tree
    "classifier__max_depth": [
        2, 3, 4, 5, 6, 8
    ],
    # Learning rate / shrinkage
    "classifier__learning_rate": [
        0.01, 0.03, 0.05, 0.1, 0.2
    ],
    # Fraction of training rows used for each tree
    "classifier__subsample": [
        0.6, 0.7, 0.8, 0.9, 1.0
    ],
    # Fraction of predictor columns used for each tree
    "classifier__colsample_bytree": [
        0.6, 0.7, 0.8, 0.9, 1.0
    ],
    # Minimum sum of instance weights required in a child
    "classifier__min_child_weight": [
        1, 2, 3, 5, 7
    ],
    # Minimum loss reduction required for a split
    "classifier__gamma": [
        0, 0.1, 0.3, 0.5, 1, 2
    ],
    # L1 regularization
    "classifier__reg_alpha": [
        0, 0.001, 0.01, 0.1, 1, 5
    ],
    # L2 regularization
    "classifier__reg_lambda": [
        0.5, 1, 2, 5, 10
    ]
}
# =========================
# 7. MODEL EVALUATION FUNCTION
# =========================
def evaluate_model(model, X_test, y_test, model_name):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(
        y_test,
        predictions
    )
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
    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )
    metrics = {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    }
    return metrics, predictions, probabilities
# =========================
# 8. RUN BOTH TRAIN-TEST SPLITS
# =========================
all_results = []
all_predictions = {}
all_best_parameters = {}
all_feature_importances = {}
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
    print("\nTraining set shape:")
    print(X_train.shape)
    print("\nTesting set shape:")
    print(X_test.shape)
    print("\nTraining target distribution (%):")
    print(
        (y_train.value_counts(normalize=True).sort_index() * 100)
        .round(2)
    )
    print("\nTesting target distribution (%):")
    print(
        (y_test.value_counts(normalize=True).sort_index() * 100)
        .round(2)
    )
    # ------------------------------------
    # 8.2 INITIAL MODEL TRAINING
    # ------------------------------------
    print("\nTraining initial XGBoost model...")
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
            f"Initial XGBoost ({split_name})"
        )
    )
    all_results.append({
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
    print("\nStarting XGBoost hyperparameter tuning...")
    print("Using RandomizedSearchCV.")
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
    for parameter, value in search.best_params_.items():
        print(f"{parameter}: {value}")
    print("\nBest cross-validation ROC-AUC:")
    print(round(search.best_score_, 4))
    # ------------------------------------
    # 8.5 FINAL MODEL TRAINING
    # ------------------------------------
    print("\nTraining final tuned XGBoost model...")
    # With refit=True, RandomizedSearchCV has already
    # refitted the best pipeline on the full training set.
    final_model = search.best_estimator_
    # Save trained model
    model_path = os.path.join(
        OUTPUT_DIR,
        f"xgboost_model_{split_name}.joblib"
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
            f"Tuned XGBoost ({split_name})"
        )
    )
    all_results.append({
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
    all_best_parameters[split_name] = best_params_df
    # ------------------------------------
    # 8.9 SAVE CROSS-VALIDATION RESULTS
    # ------------------------------------
    cv_results_df = pd.DataFrame(search.cv_results_)
    cv_path = os.path.join(
        OUTPUT_DIR,
        f"cv_results_{split_name}.csv"
    )
    cv_results_df.to_csv(
        cv_path,
        index=False
    )
    # ------------------------------------
    # 8.10 FEATURE IMPORTANCE
    # ------------------------------------
    trained_xgb = final_model.named_steps["classifier"]
    feature_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": trained_xgb.feature_importances_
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
    all_feature_importances[split_name] = feature_importance
    # ------------------------------------
    # 8.11 FEATURE IMPORTANCE PLOT
    # ------------------------------------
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
        f"XGBoost Feature Importance ({split_name})",
        fontsize=15
    )
    plt.xlabel("Feature Importance")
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
    # 8.12 CONFUSION MATRIX PLOT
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
        xticklabels=[
            "No Diabetes (0)",
            "Diabetes (1)"
        ],
        yticklabels=[
            "No Diabetes (0)",
            "Diabetes (1)"
        ]
    )
    plt.title(
        f"XGBoost Confusion Matrix ({split_name})",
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
    # ------------------------------------
    # 8.13 ROC CURVE
    # ------------------------------------
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(
        y_test,
        final_probabilities
    )
    plt.figure(figsize=(7, 6))
    plt.plot(
        fpr,
        tpr,
        label=f"XGBoost (AUC = {final_metrics['ROC-AUC']:.3f})"
    )
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )
    plt.title(
        f"ROC Curve ({split_name})",
        fontsize=14
    )
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"roc_curve_{split_name}.png"
        ),
        dpi=300
    )
    plt.show()
    plt.close()
# =========================
# 9. MODEL PERFORMANCE COMPARISON
# =========================
print("\n\n======================================")
print("XGBOOST MODEL PERFORMANCE COMPARISON")
print("======================================")
results_df = pd.DataFrame(all_results)
print(results_df)
results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "xgboost_model_performance.csv"
    ),
    index=False
)
# =========================
# 10. SAVE RESULTS TO EXCEL
# =========================
excel_path = os.path.join(
    OUTPUT_DIR,
    "XGBoost_Complete_Results.xlsx"
)
with pd.ExcelWriter(
    excel_path,
    engine="openpyxl"
) as writer:
    # Model performance
    results_df.to_excel(
        writer,
        sheet_name="Model_Performance",
        index=False
    )
    # Predictions for each split
    for split_name, prediction_df in all_predictions.items():
        prediction_df.to_excel(
            writer,
            sheet_name=f"Predictions_{split_name}"
        )
    # Best hyperparameters
    for split_name, params_df in all_best_parameters.items():
        params_df.to_excel(
            writer,
            sheet_name=f"Parameters_{split_name}",
            index=False
        )
    # Feature importance
    for split_name, importance_df in all_feature_importances.items():
        importance_df.to_excel(
            writer,
            sheet_name=f"Importance_{split_name}",
            index=False
        )
# =========================
# 11. FINAL SUMMARY
# =========================
print("\n======================================")
print("XGBOOST ANALYSIS COMPLETED")
print("======================================")
print("\nResults folder:")
print(OUTPUT_DIR)
print("\nGenerated files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(filename)
print("\nFinal performance comparison:")
print(results_df)
print("\nScript completed successfully.")
