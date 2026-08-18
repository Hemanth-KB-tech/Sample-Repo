from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

OOF_PATH = Path(
    "artifacts/evaluations/"
    "logistic_regression_oof_predictions.csv"
)

OUTPUT_DIR = Path(
    "artifacts/evaluations"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


TARGET_COLUMN = "non_adherent"

PROBABILITY_COLUMN = "oof_probability"


# Threshold range
THRESHOLDS = np.round(
    np.arange(
        0.20,
        0.81,
        0.01
    ),
    2
)


# ============================================================
# LOAD OOF PREDICTIONS
# ============================================================

print("=" * 70)
print("STEP 11 - THRESHOLD ANALYSIS")
print("=" * 70)

print("\nLoading OOF predictions...")

df = pd.read_csv(
    OOF_PATH,
    dtype={
        "member_id": "string",
        "base_profile_id": "string",
        "plan_key": "string",
    }
)

print("OOF predictions loaded successfully.")

print(
    f"\nRows : {len(df)}"
)


# ============================================================
# VALIDATION
# ============================================================

assert len(df) == 2400

assert df[TARGET_COLUMN].notna().all()

assert df[PROBABILITY_COLUMN].notna().all()

assert (
    df[PROBABILITY_COLUMN].between(0, 1).all()
)


# ============================================================
# BASELINE OOF METRICS @ 0.50
# ============================================================

y_true = df[TARGET_COLUMN].astype(int)

probabilities = df[PROBABILITY_COLUMN]


# ============================================================
# THRESHOLD EVALUATION
# ============================================================

results = []


for threshold in THRESHOLDS:

    predictions = (
        probabilities >= threshold
    ).astype(int)


    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            predictions
        )
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )


    results.append({
        "threshold": threshold,

        "accuracy": accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,

        "true_negatives":
            tn,

        "false_positives":
            fp,

        "false_negatives":
            fn,

        "true_positives":
            tp,
    })


results_df = pd.DataFrame(
    results
)


# ============================================================
# RANK THRESHOLDS
# ============================================================

# Primary threshold criterion:
# balanced accuracy.
#
# Secondary criterion:
# F1 score.
#
# Final tie breaker:
# accuracy.

ranked_df = results_df.sort_values(
    by=[
        "balanced_accuracy",
        "f1",
        "accuracy"
    ],
    ascending=False
).reset_index(drop=True)


# ============================================================
# DEFAULT 0.50
# ============================================================

default_row = results_df[
    results_df["threshold"] == 0.50
].iloc[0]


# ============================================================
# BEST THRESHOLD
# ============================================================

best_row = ranked_df.iloc[0]

best_threshold = (
    best_row["threshold"]
)


# ============================================================
# PRINT DEFAULT
# ============================================================

print("\n" + "=" * 70)
print("DEFAULT THRESHOLD = 0.50")
print("=" * 70)

print(
    f"Accuracy          : "
    f"{default_row['accuracy']:.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{default_row['balanced_accuracy']:.4f}"
)

print(
    f"Precision         : "
    f"{default_row['precision']:.4f}"
)

print(
    f"Recall            : "
    f"{default_row['recall']:.4f}"
)

print(
    f"F1                : "
    f"{default_row['f1']:.4f}"
)


# ============================================================
# PRINT TOP THRESHOLDS
# ============================================================

print("\n" + "=" * 70)
print("TOP 10 THRESHOLDS")
print("=" * 70)

print(
    ranked_df.head(10).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# BEST THRESHOLD
# ============================================================

print("\n" + "=" * 70)
print("SELECTED DEVELOPMENT THRESHOLD")
print("=" * 70)

print(
    f"Threshold          : "
    f"{best_threshold:.2f}"
)

print(
    f"Accuracy           : "
    f"{best_row['accuracy']:.4f}"
)

print(
    f"Balanced Accuracy  : "
    f"{best_row['balanced_accuracy']:.4f}"
)

print(
    f"Precision          : "
    f"{best_row['precision']:.4f}"
)

print(
    f"Recall             : "
    f"{best_row['recall']:.4f}"
)

print(
    f"F1 Score           : "
    f"{best_row['f1']:.4f}"
)

print(
    f"TN                 : "
    f"{int(best_row['true_negatives'])}"
)

print(
    f"FP                 : "
    f"{int(best_row['false_positives'])}"
)

print(
    f"FN                 : "
    f"{int(best_row['false_negatives'])}"
)

print(
    f"TP                 : "
    f"{int(best_row['true_positives'])}"
)


# ============================================================
# SAVE ALL THRESHOLD RESULTS
# ============================================================

all_threshold_path = (
    OUTPUT_DIR /
    "threshold_analysis_all.csv"
)

results_df.to_csv(
    all_threshold_path,
    index=False
)


# ============================================================
# SAVE RANKED RESULTS
# ============================================================

ranked_path = (
    OUTPUT_DIR /
    "threshold_analysis_ranked.csv"
)

ranked_df.to_csv(
    ranked_path,
    index=False
)


# ============================================================
# SAVE SELECTED THRESHOLD
# ============================================================

selected_threshold = pd.DataFrame([
    {
        "selected_threshold":
            best_threshold,

        "selection_basis":
            "development OOF balanced accuracy, "
            "then F1, then accuracy",

        "accuracy":
            best_row["accuracy"],

        "balanced_accuracy":
            best_row["balanced_accuracy"],

        "precision":
            best_row["precision"],

        "recall":
            best_row["recall"],

        "f1":
            best_row["f1"],
    }
])

selected_path = (
    OUTPUT_DIR /
    "selected_threshold.csv"
)

selected_threshold.to_csv(
    selected_path,
    index=False
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("THRESHOLD ANALYSIS COMPLETED")
print("=" * 70)

print("\nSaved:")

print(
    f"  {all_threshold_path}"
)

print(
    f"  {ranked_path}"
)

print(
    f"  {selected_path}"
)

print(
    "\nThreshold was selected using "
    "development OOF predictions only."
)

print(
    "The 600-row test set has NOT been used."
)