from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

EVALUATION_DIR = Path(
    "artifacts/evaluations"
)


# ============================================================
# LOAD RESULTS
# ============================================================

print("=" * 70)
print("STEP 9 - MODEL COMPARISON")
print("=" * 70)


# Logistic Regression
logistic = pd.read_csv(
    EVALUATION_DIR /
    "logistic_regression_cv_summary.csv"
)

best_logistic = logistic.loc[
    logistic["mean_roc_auc"].idxmax()
]


# Decision Tree
tree = pd.read_csv(
    EVALUATION_DIR /
    "decision_tree_cv_summary.csv"
)

best_tree = tree.loc[
    tree["mean_roc_auc"].idxmax()
]


# Random Forest
forest = pd.read_csv(
    EVALUATION_DIR /
    "random_forest_cv_summary.csv"
)

best_forest = forest.loc[
    forest["mean_roc_auc"].idxmax()
]


# ============================================================
# CREATE COMPARISON TABLE
# ============================================================

comparison = pd.DataFrame([
    {
        "model": "Logistic Regression",
        "accuracy": best_logistic["mean_accuracy"],
        "balanced_accuracy":
            best_logistic["mean_balanced_accuracy"],
        "precision":
            best_logistic["mean_precision"],
        "recall":
            best_logistic["mean_recall"],
        "f1":
            best_logistic["mean_f1"],
        "roc_auc":
            best_logistic["mean_roc_auc"],
        "pr_auc":
            best_logistic["mean_average_precision"],
        "brier_score":
            best_logistic["mean_brier_score"],
    },
    {
        "model": "Decision Tree",
        "accuracy": best_tree["mean_accuracy"],
        "balanced_accuracy":
            best_tree["mean_balanced_accuracy"],
        "precision":
            best_tree["mean_precision"],
        "recall":
            best_tree["mean_recall"],
        "f1":
            best_tree["mean_f1"],
        "roc_auc":
            best_tree["mean_roc_auc"],
        "pr_auc":
            best_tree["mean_average_precision"],
        "brier_score":
            best_tree["mean_brier_score"],
    },
    {
        "model": "Random Forest",
        "accuracy": best_forest["mean_accuracy"],
        "balanced_accuracy":
            best_forest["mean_balanced_accuracy"],
        "precision":
            best_forest["mean_precision"],
        "recall":
            best_forest["mean_recall"],
        "f1":
            best_forest["mean_f1"],
        "roc_auc":
            best_forest["mean_roc_auc"],
        "pr_auc":
            best_forest["mean_average_precision"],
        "brier_score":
            best_forest["mean_brier_score"],
    }
])


# ============================================================
# SORT BY ROC-AUC
# ============================================================

comparison = comparison.sort_values(
    "roc_auc",
    ascending=False
).reset_index(drop=True)


# ============================================================
# DISPLAY
# ============================================================

print("\nModel comparison:")
print()

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# SELECT CURRENT BEST MODEL
# ============================================================

best_model = comparison.iloc[0]


print("\n" + "=" * 70)
print("CURRENT DEVELOPMENT MODEL")
print("=" * 70)

print(
    f"Model      : {best_model['model']}"
)

print(
    f"Accuracy   : "
    f"{best_model['accuracy']:.4f}"
)

print(
    f"ROC-AUC    : "
    f"{best_model['roc_auc']:.4f}"
)

print(
    f"PR-AUC     : "
    f"{best_model['pr_auc']:.4f}"
)

print(
    f"F1         : "
    f"{best_model['f1']:.4f}"
)


# ============================================================
# SAVE
# ============================================================

output_path = (
    EVALUATION_DIR /
    "candidate_model_comparison.csv"
)

comparison.to_csv(
    output_path,
    index=False
)


print(
    f"\nSaved to: {output_path}"
)