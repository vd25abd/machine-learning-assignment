# ChatGPT-generated evaluation script (prompt P5), copied verbatim from the ChatGPT web UI (file name given by ChatGPT:
# compare_random_forest_xgboost.py). Only change: duplicate blank lines collapsed; no logic edited.
# ================================================================
# RANDOM FOREST vs XGBOOST: COMPLETE MODEL EVALUATION
#
# Dataset: MLNN_data_model_ready.csv
# Target: Outcome (0 = No Diabetes, 1 = Diabetes)
#
# Splits:
#   1. Stratified 80/20, random_state=42
#   2. Stratified 70/30, random_state=42
#
# Evaluation:
#   - Initial and tuned models
#   - RandomizedSearchCV with stratified 5-fold CV
#   - Accuracy, precision, recall, specificity
#   - F1, balanced accuracy, ROC-AUC, PR-AUC
#   - Matthews correlation coefficient
#   - Brier score and log loss
#   - Confusion matrices
#   - ROC curves
#   - Precision-recall curves
#   - Feature importance
#   - Random Forest tree-count learning curves
#   - XGBoost boosting-iteration learning curves
#   - Comparison and automatic recommendation
#
# Outputs are saved in Model_Comparison_Results/
# ================================================================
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    brier_score_loss,
    log_loss,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
# =========================
# 2. CONFIGURATION
# =========================
FILE_PATH = "MLNN_data_model_ready.csv"
TARGET = "Outcome"
RANDOM_STATE = 42
OUTPUT_DIR = "Model_Comparison_Results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
# Hyperparameter tuning settings
N_ITER_RF = 25
N_ITER_XGB = 25
CV_FOLDS = 5
# Inner validation fraction used only for learning curves
CURVE_VALIDATION_SIZE = 0.20
# Positive class
POSITIVE_CLASS = 1
# Classification threshold
THRESHOLD = 0.50
# Plot settings
DPI = 300
# =========================
# 3. LOAD AND CHECK DATA
# =========================
print("\n==============================================")
print("RANDOM FOREST vs XGBOOST")
print("==============================================")
df = pd.read_csv(FILE_PATH)
print("\nDataset shape:", df.shape)
print("\nFirst five records:")
print(df.head())
if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' was not found. "
        f"Available columns: {df.columns.tolist()}"
    )
df = df.dropna(subset=[TARGET]).copy()
X = df.drop(columns=[TARGET]).copy()
y = pd.to_numeric(
    df[TARGET],
    errors="raise"
).astype(int)
if set(y.unique()) != {0, 1}:
    raise ValueError(
        "Outcome must contain exactly 0 and 1. "
        f"Found: {sorted(y.unique().tolist())}"
    )
# Convert predictors to numeric
for col in X.columns:
    X[col] = pd.to_numeric(
        X[col],
        errors="coerce"
    )
# Remove predictors that are completely missing
empty_columns = X.columns[
    X.isna().all()
].tolist()
if empty_columns:
    print("\nRemoving completely empty columns:")
    print(empty_columns)
    X = X.drop(columns=empty_columns)
if X.shape[1] == 0:
    raise ValueError("No usable predictor columns remain.")
FEATURE_NAMES = X.columns.tolist()
print("\nPredictor columns:")
print(FEATURE_NAMES)
print("\nTarget counts:")
print(y.value_counts().sort_index())
print("\nTarget percentages:")
print(
    (y.value_counts(normalize=True).sort_index() * 100).round(2)
)
print("\nMissing predictor values:")
print(X.isnull().sum())
# =========================
# 4. DEFINE HYPERPARAMETER SPACES
# =========================
# Random Forest search space
RF_PARAMETERS = {
    "classifier__n_estimators": [
        100, 200, 300, 500
    ],
    "classifier__max_depth": [
        None, 5, 10, 15, 20, 30
    ],
    "classifier__min_samples_split": [
        2, 5, 10, 15
    ],
    "classifier__min_samples_leaf": [
        1, 2, 4, 6
    ],
    "classifier__max_features": [
        "sqrt", "log2", None
    ],
    "classifier__class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ]
}
# XGBoost search space
XGB_PARAMETERS = {
    "classifier__n_estimators": [
        100, 200, 300, 500
    ],
    "classifier__max_depth": [
        2, 3, 4, 5, 6, 8
    ],
    "classifier__learning_rate": [
        0.01, 0.03, 0.05, 0.1, 0.2
    ],
    "classifier__subsample": [
        0.6, 0.7, 0.8, 0.9, 1.0
    ],
    "classifier__colsample_bytree": [
        0.6, 0.7, 0.8, 0.9, 1.0
    ],
    "classifier__min_child_weight": [
        1, 2, 3, 5, 7
    ],
    "classifier__gamma": [
        0, 0.1, 0.3, 0.5, 1, 2
    ],
    "classifier__reg_alpha": [
        0, 0.001, 0.01, 0.1, 1, 5
    ],
    "classifier__reg_lambda": [
        0.5, 1, 2, 5, 10
    ]
}
# =========================
# 5. INITIAL MODEL PIPELINES
# =========================
def make_rf_pipeline():
    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=None,
                random_state=RANDOM_STATE,
                n_jobs=1
            )
        )
    ])
def make_xgb_pipeline():
    return Pipeline([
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
                n_jobs=1,
                verbosity=0
            )
        )
    ])
# =========================
# 6. MODEL EVALUATION FUNCTION
# =========================
def evaluate_model(
    model,
    X_test,
    y_test,
    model_name,
    threshold=THRESHOLD
):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (
        probabilities >= threshold
    ).astype(int)
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )
    tn, fp, fn, tp = cm.ravel()
    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0
    )
    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(
            y_test, predictions
        ),
        "Precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),
        "Specificity": specificity,
        "F1": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_test,
            predictions
        ),
        "ROC_AUC": roc_auc_score(
            y_test,
            probabilities
        ),
        "PR_AUC": average_precision_score(
            y_test,
            probabilities
        ),
        "MCC": matthews_corrcoef(
            y_test,
            predictions
        ),
        "Brier_Score": brier_score_loss(
            y_test,
            probabilities
        ),
        "Log_Loss": log_loss(
            y_test,
            probabilities,
            labels=[0, 1]
        )
    }
    print("\n----------------------------------------------")
    print(model_name)
    print("----------------------------------------------")
    for key, value in metrics.items():
        if key != "Model":
            print(f"{key}: {value:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[
                "No Diabetes (0)",
                "Diabetes (1)"
            ],
            zero_division=0
        )
    )
    return metrics, predictions, probabilities, cm
# =========================
# 7. CONFUSION MATRIX PLOT
# =========================
def save_confusion_matrix(
    cm,
    model_name,
    split_name
):
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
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
        f"{model_name} Confusion Matrix ({split_name})"
    )
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()
    filename = (
        f"confusion_matrix_{model_name}_{split_name}.png"
    )
    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=DPI,
        bbox_inches="tight"
    )
    plt.close()
# =========================
# 8. ROC AND PRECISION-RECALL PLOTS
# =========================
def save_comparison_curves(
    y_test,
    probability_dict,
    split_name
):
    # ROC curve
    plt.figure(figsize=(7, 6))
    for model_name, probabilities in probability_dict.items():
        fpr, tpr, _ = roc_curve(
            y_test,
            probabilities
        )
        auc_value = roc_auc_score(
            y_test,
            probabilities
        )
        plt.plot(
            fpr,
            tpr,
            label=f"{model_name} (AUC={auc_value:.3f})"
        )
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="grey",
        label="Random Classifier"
    )
    plt.title(f"ROC Curve Comparison ({split_name})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"roc_comparison_{split_name}.png"
        ),
        dpi=DPI
    )
    plt.close()
    # Precision-recall curve
    plt.figure(figsize=(7, 6))
    for model_name, probabilities in probability_dict.items():
        precision, recall, _ = precision_recall_curve(
            y_test,
            probabilities
        )
        ap = average_precision_score(
            y_test,
            probabilities
        )
        plt.plot(
            recall,
            precision,
            label=f"{model_name} (AP={ap:.3f})"
        )
    baseline = y_test.mean()
    plt.axhline(
        baseline,
        linestyle="--",
        color="grey",
        label=f"Positive-class prevalence={baseline:.3f}"
    )
    plt.title(
        f"Precision-Recall Curve Comparison ({split_name})"
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"precision_recall_comparison_{split_name}.png"
        ),
        dpi=DPI
    )
    plt.close()
# =========================
# 9. FEATURE IMPORTANCE PLOT
# =========================
def save_feature_importance(
    model,
    feature_names,
    model_name,
    split_name
):
    classifier = model.named_steps["classifier"]
    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": classifier.feature_importances_
    })
    importance = importance.sort_values(
        "Importance",
        ascending=False
    )
    importance.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"feature_importance_{model_name}_{split_name}.csv"
        ),
        index=False
    )
    plt.figure(figsize=(9, 6))
    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        hue="Feature",
        palette="viridis",
        legend=False
    )
    plt.title(
        f"{model_name} Feature Importance ({split_name})"
    )
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"feature_importance_{model_name}_{split_name}.png"
        ),
        dpi=DPI,
        bbox_inches="tight"
    )
    plt.close()
    return importance
# =========================
# 10. RANDOM FOREST TREE-COUNT CURVES
# =========================
def random_forest_learning_curves(
    X_train,
    y_train,
    best_parameters,
    split_name
):
    print("\nGenerating Random Forest tree-count curves...")
    # Create an internal training/validation split
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=CURVE_VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train
    )
    # Impute using only the internal training portion
    imputer = SimpleImputer(strategy="median")
    X_fit_imp = imputer.fit_transform(X_fit)
    X_val_imp = imputer.transform(X_val)
    params = {
        key.replace("classifier__", ""): value
        for key, value in best_parameters.items()
    }
    max_trees = params.pop("n_estimators")
    # Warm start allows trees to be added progressively
    rf = RandomForestClassifier(
        **params,
        n_estimators=1,
        warm_start=True,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    tree_counts = []
    train_losses = []
    validation_losses = []
    train_aucs = []
    validation_aucs = []
    for n_trees in range(1, max_trees + 1):
        rf.set_params(n_estimators=n_trees)
        rf.fit(
            X_fit_imp,
            y_fit
        )
        train_prob = rf.predict_proba(X_fit_imp)[:, 1]
        val_prob = rf.predict_proba(X_val_imp)[:, 1]
        train_losses.append(
            log_loss(y_fit, train_prob, labels=[0, 1])
        )
        validation_losses.append(
            log_loss(y_val, val_prob, labels=[0, 1])
        )
        train_aucs.append(
            roc_auc_score(y_fit, train_prob)
        )
        validation_aucs.append(
            roc_auc_score(y_val, val_prob)
        )
        tree_counts.append(n_trees)
    # Save curve data
    curve_df = pd.DataFrame({
        "Number_of_Trees": tree_counts,
        "Training_Log_Loss": train_losses,
        "Validation_Log_Loss": validation_losses,
        "Training_ROC_AUC": train_aucs,
        "Validation_ROC_AUC": validation_aucs
    })
    curve_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"rf_learning_curve_data_{split_name}.csv"
        ),
        index=False
    )
    # Plot training and validation log loss
    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5)
    )
    axes[0].plot(
        tree_counts,
        train_losses,
        label="Training Log Loss"
    )
    axes[0].plot(
        tree_counts,
        validation_losses,
        label="Validation Log Loss"
    )
    axes[0].set_title(
        f"Random Forest Log Loss ({split_name})"
    )
    axes[0].set_xlabel("Number of Trees")
    axes[0].set_ylabel("Log Loss")
    axes[0].legend()
    # Plot ROC-AUC
    axes[1].plot(
        tree_counts,
        train_aucs,
        label="Training ROC-AUC"
    )
    axes[1].plot(
        tree_counts,
        validation_aucs,
        label="Validation ROC-AUC"
    )
    axes[1].set_title(
        f"Random Forest ROC-AUC ({split_name})"
    )
    axes[1].set_xlabel("Number of Trees")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"rf_learning_curves_{split_name}.png"
        ),
        dpi=DPI
    )
    plt.close()
    return curve_df
# =========================
# 11. XGBOOST BOOSTING-ITERATION CURVES
# =========================
def xgboost_learning_curves(
    X_train,
    y_train,
    best_parameters,
    split_name
):
    print("\nGenerating XGBoost boosting-iteration curves...")
    # Internal validation split
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=CURVE_VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train
    )
    # Fit imputer only on internal training portion
    imputer = SimpleImputer(strategy="median")
    X_fit_imp = imputer.fit_transform(X_fit)
    X_val_imp = imputer.transform(X_val)
    params = {
        key.replace("classifier__", ""): value
        for key, value in best_parameters.items()
    }
    xgb = XGBClassifier(
        **params,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0
    )
    xgb.fit(
        X_fit_imp,
        y_fit,
        eval_set=[
            (X_fit_imp, y_fit),
            (X_val_imp, y_val)
        ],
        verbose=False
    )
    eval_results = xgb.evals_result()
    train_loss = eval_results["validation_0"]["logloss"]
    val_loss = eval_results["validation_1"]["logloss"]
    iterations = np.arange(1, len(train_loss) + 1)
    curve_df = pd.DataFrame({
        "Boosting_Iteration": iterations,
        "Training_Log_Loss": train_loss,
        "Validation_Log_Loss": val_loss
    })
    curve_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"xgb_learning_curve_data_{split_name}.csv"
        ),
        index=False
    )
    plt.figure(figsize=(9, 6))
    plt.plot(
        iterations,
        train_loss,
        label="Training Log Loss"
    )
    plt.plot(
        iterations,
        val_loss,
        label="Validation Log Loss"
    )
    plt.title(
        f"XGBoost Training vs Validation Loss ({split_name})"
    )
    plt.xlabel("Boosting Iteration")
    plt.ylabel("Log Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"xgb_learning_curve_{split_name}.png"
        ),
        dpi=DPI
    )
    plt.close()
    return curve_df
# =========================
# 12. MODEL TUNING FUNCTION
# =========================
def tune_model(
    pipeline,
    parameter_space,
    n_iter,
    X_train,
    y_train,
    model_name
):
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_space,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        refit=True,
        return_train_score=True
    )
    print(f"\nTuning {model_name}...")
    search.fit(
        X_train,
        y_train
    )
    print(f"\nBest {model_name} parameters:")
    print(search.best_params_)
    print(
        f"\nBest CV ROC-AUC: {search.best_score_:.4f}"
    )
    print(
        f"CV ROC-AUC standard deviation: "
        f"{search.cv_results_['std_test_score'][search.best_index_]:.4f}"
    )
    return search
# =========================
# 13. RUN BOTH DATA SPLITS
# =========================
all_metrics = []
all_predictions = {}
all_best_parameters = {}
all_cv_summaries = {}
all_importances = {}
all_curve_data = {}
split_configurations = [
    (0.80, 0.20, "80_20"),
    (0.70, 0.30, "70_30")
]
for train_size, test_size, split_name in split_configurations:
    print("\n\n")
    print("=" * 65)
    print(f"STRATIFIED {split_name} TRAIN-TEST SPLIT")
    print("=" * 65)
    # ------------------------------------------------
    # 13.1 OUTER TRAIN-TEST SPLIT
    # ------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=train_size,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y
    )
    print("\nTraining shape:", X_train.shape)
    print("Testing shape:", X_test.shape)
    print("\nTraining class proportions:")
    print(y_train.value_counts(normalize=True).sort_index())
    print("\nTesting class proportions:")
    print(y_test.value_counts(normalize=True).sort_index())
    # ------------------------------------------------
    # 13.2 INITIAL RANDOM FOREST
    # ------------------------------------------------
    print("\n" + "-" * 55)
    print("INITIAL RANDOM FOREST")
    print("-" * 55)
    rf_initial = make_rf_pipeline()
    rf_initial.fit(
        X_train,
        y_train
    )
    rf_initial_metrics, _, _, _ = evaluate_model(
        rf_initial,
        X_test,
        y_test,
        f"RF Initial {split_name}"
    )
    all_metrics.append({
        "Split": split_name,
        "Stage": "Initial",
        **rf_initial_metrics
    })
    # ------------------------------------------------
    # 13.3 INITIAL XGBOOST
    # ------------------------------------------------
    print("\n" + "-" * 55)
    print("INITIAL XGBOOST")
    print("-" * 55)
    xgb_initial = make_xgb_pipeline()
    xgb_initial.fit(
        X_train,
        y_train
    )
    xgb_initial_metrics, _, _, _ = evaluate_model(
        xgb_initial,
        X_test,
        y_test,
        f"XGB Initial {split_name}"
    )
    all_metrics.append({
        "Split": split_name,
        "Stage": "Initial",
        **xgb_initial_metrics
    })
    # ------------------------------------------------
    # 13.4 TUNE RANDOM FOREST
    # ------------------------------------------------
    rf_search = tune_model(
        make_rf_pipeline(),
        RF_PARAMETERS,
        N_ITER_RF,
        X_train,
        y_train,
        "Random Forest"
    )
    rf_final = rf_search.best_estimator_
    # Save tuned RF model
    joblib.dump(
        rf_final,
        os.path.join(
            OUTPUT_DIR,
            f"rf_final_{split_name}.joblib"
        )
    )
    # ------------------------------------------------
    # 13.5 TUNE XGBOOST
    # ------------------------------------------------
    xgb_search = tune_model(
        make_xgb_pipeline(),
        XGB_PARAMETERS,
        N_ITER_XGB,
        X_train,
        y_train,
        "XGBoost"
    )
    xgb_final = xgb_search.best_estimator_
    # Save tuned XGB model
    joblib.dump(
        xgb_final,
        os.path.join(
            OUTPUT_DIR,
            f"xgb_final_{split_name}.joblib"
        )
    )
    # ------------------------------------------------
    # 13.6 SAVE TUNING INFORMATION
    # ------------------------------------------------
    all_best_parameters[f"RF_{split_name}"] = pd.DataFrame(
        list(rf_search.best_params_.items()),
        columns=["Parameter", "Best_Value"]
    )
    all_best_parameters[f"XGB_{split_name}"] = pd.DataFrame(
        list(xgb_search.best_params_.items()),
        columns=["Parameter", "Best_Value"]
    )
    all_cv_summaries[f"RF_{split_name}"] = pd.DataFrame({
        "Model": ["Random Forest"],
        "Best_CV_ROC_AUC": [rf_search.best_score_],
        "CV_ROC_AUC_Std": [
            rf_search.cv_results_["std_test_score"][rf_search.best_index_]
        ]
    })
    all_cv_summaries[f"XGB_{split_name}"] = pd.DataFrame({
        "Model": ["XGBoost"],
        "Best_CV_ROC_AUC": [xgb_search.best_score_],
        "CV_ROC_AUC_Std": [
            xgb_search.cv_results_["std_test_score"][xgb_search.best_index_]
        ]
    })
    pd.DataFrame(
        rf_search.cv_results_
    ).to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"rf_cv_results_{split_name}.csv"
        ),
        index=False
    )
    pd.DataFrame(
        xgb_search.cv_results_
    ).to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"xgb_cv_results_{split_name}.csv"
        ),
        index=False
    )
    # ------------------------------------------------
    # 13.7 FINAL RANDOM FOREST EVALUATION
    # ------------------------------------------------
    print("\n" + "-" * 55)
    print("TUNED RANDOM FOREST TEST EVALUATION")
    print("-" * 55)
    rf_metrics, rf_predictions, rf_probabilities, rf_cm = (
        evaluate_model(
            rf_final,
            X_test,
            y_test,
            f"RF Tuned {split_name}"
        )
    )
    all_metrics.append({
        "Split": split_name,
        "Stage": "Tuned",
        **rf_metrics
    })
    save_confusion_matrix(
        rf_cm,
        "RandomForest",
        split_name
    )
    # ------------------------------------------------
    # 13.8 FINAL XGBOOST EVALUATION
    # ------------------------------------------------
    print("\n" + "-" * 55)
    print("TUNED XGBOOST TEST EVALUATION")
    print("-" * 55)
    xgb_metrics, xgb_predictions, xgb_probabilities, xgb_cm = (
        evaluate_model(
            xgb_final,
            X_test,
            y_test,
            f"XGB Tuned {split_name}"
        )
    )
    all_metrics.append({
        "Split": split_name,
        "Stage": "Tuned",
        **xgb_metrics
    })
    save_confusion_matrix(
        xgb_cm,
        "XGBoost",
        split_name
    )
    # ------------------------------------------------
    # 13.9 COMPARATIVE ROC AND PR CURVES
    # ------------------------------------------------
    probability_dict = {
        "Random Forest": rf_probabilities,
        "XGBoost": xgb_probabilities
    }
    save_comparison_curves(
        y_test,
        probability_dict,
        split_name
    )
    # ------------------------------------------------
    # 13.10 SAVE PREDICTIONS
    # ------------------------------------------------
    prediction_df = pd.DataFrame({
        "Actual_Outcome": y_test.values,
        "RF_Predicted": rf_predictions,
        "RF_Probability": rf_probabilities,
        "XGB_Predicted": xgb_predictions,
        "XGB_Probability": xgb_probabilities
    }, index=y_test.index)
    prediction_df.index.name = "Original_Row_Index"
    prediction_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"predictions_{split_name}.csv"
        )
    )
    all_predictions[split_name] = prediction_df
    # ------------------------------------------------
    # 13.11 FEATURE IMPORTANCE
    # ------------------------------------------------
    rf_importance = save_feature_importance(
        rf_final,
        FEATURE_NAMES,
        "RandomForest",
        split_name
    )
    xgb_importance = save_feature_importance(
        xgb_final,
        FEATURE_NAMES,
        "XGBoost",
        split_name
    )
    all_importances[f"RF_{split_name}"] = rf_importance
    all_importances[f"XGB_{split_name}"] = xgb_importance
    # ------------------------------------------------
    # 13.12 RANDOM FOREST TREE-COUNT CURVES
    # ------------------------------------------------
    rf_curve = random_forest_learning_curves(
        X_train,
        y_train,
        rf_search.best_params_,
        split_name
    )
    all_curve_data[f"RF_{split_name}"] = rf_curve
    # ------------------------------------------------
    # 13.13 XGBOOST BOOSTING-ITERATION CURVES
    # ------------------------------------------------
    xgb_curve = xgboost_learning_curves(
        X_train,
        y_train,
        xgb_search.best_params_,
        split_name
    )
    all_curve_data[f"XGB_{split_name}"] = xgb_curve
# =========================
# 14. PERFORMANCE COMPARISON
# =========================
results_df = pd.DataFrame(all_metrics)
print("\n\n")
print("=" * 65)
print("COMPLETE MODEL PERFORMANCE COMPARISON")
print("=" * 65)
print(results_df.to_string(index=False))
results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "all_model_metrics.csv"
    ),
    index=False
)
# =========================
# 15. COMPARE TUNING EFFECT
# =========================
print("\n" + "=" * 65)
print("EFFECT OF HYPERPARAMETER TUNING")
print("=" * 65)
tuning_rows = []
for split_name in ["80_20", "70_30"]:
    for model_name in ["RF", "XGB"]:
        initial_row = results_df[
            (results_df["Split"] == split_name) &
            (results_df["Stage"] == "Initial") &
            (results_df["Model"].str.startswith(model_name))
        ]
        tuned_row = results_df[
            (results_df["Split"] == split_name) &
            (results_df["Stage"] == "Tuned") &
            (results_df["Model"].str.startswith(model_name))
        ]
        if len(initial_row) == 1 and len(tuned_row) == 1:
            metrics_to_compare = [
                "Accuracy",
                "Recall",
                "Specificity",
                "F1",
                "ROC_AUC",
                "PR_AUC",
                "Balanced_Accuracy"
            ]
            for metric in metrics_to_compare:
                before = initial_row.iloc[0][metric]
                after = tuned_row.iloc[0][metric]
                tuning_rows.append({
                    "Split": split_name,
                    "Model": model_name,
                    "Metric": metric,
                    "Initial": before,
                    "Tuned": after,
                    "Change": after - before
                })
tuning_effect_df = pd.DataFrame(tuning_rows)
print(tuning_effect_df.to_string(index=False))
tuning_effect_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "tuning_effect.csv"
    ),
    index=False
)
# =========================
# 16. COMPARE PERFORMANCE ACROSS SPLITS
# =========================
tuned_results = results_df[
    results_df["Stage"] == "Tuned"
].copy()
split_comparison = tuned_results.pivot(
    index="Model",
    columns="Split",
    values=[
        "Accuracy",
        "Recall",
        "Specificity",
        "F1",
        "ROC_AUC",
        "PR_AUC",
        "Balanced_Accuracy",
        "MCC"
    ]
)
print("\nPerformance across splits:")
print(split_comparison)
split_comparison.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "split_performance_comparison.csv"
    )
)
# =========================
# 17. AUTOMATIC MODEL RANKING
# =========================
# Average performance over the two split configurations.
# This is a descriptive comparison, not an independent
# statistical validation because the splits overlap.
ranking = (
    tuned_results.groupby("Model")[
        [
            "Recall",
            "F1",
            "ROC_AUC",
            "PR_AUC",
            "Balanced_Accuracy",
            "MCC"
        ]
    ]
    .mean()
)
print("\nAverage tuned model performance:")
print(ranking)
# Equal-weight average of the selected metrics.
ranking["Average_Selected_Metrics"] = ranking.mean(axis=1)
ranking = ranking.sort_values(
    "Average_Selected_Metrics",
    ascending=False
)
print("\nModel ranking:")
print(ranking)
ranking.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "model_ranking.csv"
    )
)
recommended_model = ranking.index[0]
print("\n==============================================")
print("AUTOMATIC RECOMMENDATION")
print("==============================================")
print(
    f"Based on the average of recall, F1, ROC-AUC, "
    f"PR-AUC, balanced accuracy, and MCC, "
    f"the leading model is: {recommended_model}"
)
print(
    "\nReview individual metrics before making a final "
    "clinical or research decision."
)
# =========================
# 18. CREATE EXCEL REPORT
# =========================
excel_path = os.path.join(
    OUTPUT_DIR,
    "Complete_Model_Comparison_Report.xlsx"
)
with pd.ExcelWriter(
    excel_path,
    engine="openpyxl"
) as writer:
    results_df.to_excel(
        writer,
        sheet_name="All_Metrics",
        index=False
    )
    tuning_effect_df.to_excel(
        writer,
        sheet_name="Tuning_Effect",
        index=False
    )
    split_comparison.to_excel(
        writer,
        sheet_name="Split_Comparison"
    )
    ranking.to_excel(
        writer,
        sheet_name="Model_Ranking"
    )
    for name, params_df in all_best_parameters.items():
        sheet = f"Params_{name}"[:31]
        params_df.to_excel(
            writer,
            sheet_name=sheet,
            index=False
        )
    for name, cv_df in all_cv_summaries.items():
        sheet = f"CV_{name}"[:31]
        cv_df.to_excel(
            writer,
            sheet_name=sheet,
            index=False
        )
    for split_name, pred_df in all_predictions.items():
        pred_df.to_excel(
            writer,
            sheet_name=f"Predictions_{split_name}"
        )
    for name, importance_df in all_importances.items():
        sheet = f"Importance_{name}"[:31]
        importance_df.to_excel(
            writer,
            sheet_name=sheet,
            index=False
        )
# =========================
# 19. FINAL OUTPUT SUMMARY
# =========================
print("\n\n")
print("=" * 65)
print("MODEL COMPARISON COMPLETED")
print("=" * 65)
print("\nOutput folder:")
print(OUTPUT_DIR)
print("\nRecommended model based on selected metrics:")
print(recommended_model)
print("\nGenerated files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(filename)
print("\nExcel report:")
print(excel_path)
print("\nScript completed successfully.")
