from pathlib import Path

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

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
    classification_report,
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/ml_adherence_training_data_mvp_v2_3.csv"
)

SPLIT_PATH = Path(
    "artifacts/splits/fixed_group_split.csv"
)

THRESHOLD_PATH = Path(
    "artifacts/evaluations/selected_threshold.csv"
)

OUTPUT_DIR = Path(
    "artifacts/evaluations"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

FEATURE_COLUMNS = [
    "age",
    "chronic_condition_count",
    "medication_count",
    "historical_member_pdc",
    "historical_missed_fill_rate",
    "historical_mean_delay_days",
    "mean_tier_level",
    "prior_authorization_rate",
    "step_therapy_rate",
    "quantity_limit_rate",
    "nonpreferred_pharmacy_rate",
    "mean_synthetic_cost_burden",
]

TARGET_COLUMN = "non_adherent"

GROUP_COLUMN = "base_profile_id"

BEST_C = 1.0


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 12 - FINAL LOCKED TEST EVALUATION")
print("=" * 70)

print("\nLoading dataset...")

df = pd.read_csv(
    DATA_PATH,
    dtype={
        "member_id": "string",
        "base_profile_id": "string",
        "contract_id": "string",
        "plan_id": "string",
        "segment_id": "string",
        "plan_key": "string",
        "generation_version": "string",
    }
)

print("Dataset loaded successfully.")


# ============================================================
# LOAD FIXED SPLIT
# ============================================================

print("\nLoading fixed train/test split...")

split_df = pd.read_csv(
    SPLIT_PATH,
    dtype={
        "member_id": "string",
        "base_profile_id": "string",
        "plan_key": "string",
        "partition": "string",
    }
)

df = df.merge(
    split_df[
        [
            "member_id",
            "partition"
        ]
    ],
    on="member_id",
    how="left",
    validate="one_to_one"
)


# ============================================================
# SEPARATE DEVELOPMENT AND TEST
# ============================================================

development_df = df[
    df["partition"] == "development"
].copy()

test_df = df[
    df["partition"] == "test"
].copy()


print(
    f"\nDevelopment rows : "
    f"{len(development_df)}"
)

print(
    f"Development profiles : "
    f"{development_df[GROUP_COLUMN].nunique()}"
)

print(
    f"\nTest rows : "
    f"{len(test_df)}"
)

print(
    f"Test profiles : "
    f"{test_df[GROUP_COLUMN].nunique()}"
)


# ============================================================
# VALIDATE TEST SET
# ============================================================

assert len(development_df) == 2400

assert len(test_df) == 600

assert (
    development_df[GROUP_COLUMN]
    .nunique()
    == 800
)

assert (
    test_df[GROUP_COLUMN]
    .nunique()
    == 200
)


development_profiles = set(
    development_df[GROUP_COLUMN]
)

test_profiles = set(
    test_df[GROUP_COLUMN]
)

overlap = (
    development_profiles
    .intersection(test_profiles)
)

print(
    f"\nDevelopment/Test profile overlap: "
    f"{len(overlap)}"
)

assert len(overlap) == 0


# ============================================================
# LOAD LOCKED THRESHOLD
# ============================================================

threshold_df = pd.read_csv(
    THRESHOLD_PATH
)

threshold = float(
    threshold_df[
        "selected_threshold"
    ].iloc[0]
)

print(
    f"\nLocked threshold : "
    f"{threshold:.2f}"
)

assert threshold == 0.43


# ============================================================
# PREPARE DATA
# ============================================================

X_train = development_df[
    FEATURE_COLUMNS
]

y_train = development_df[
    TARGET_COLUMN
].astype(int)


X_test = test_df[
    FEATURE_COLUMNS
]

y_test = test_df[
    TARGET_COLUMN
].astype(int)


# ============================================================
# FINAL MODEL
# ============================================================

print("\n" + "=" * 70)
print("TRAINING FINAL MODEL")
print("=" * 70)

print(
    "\nModel              : Logistic Regression"
)

print(
    "Regularization C   : 1.0"
)

print(
    f"Training rows      : {len(X_train)}"
)

print(
    f"Test rows          : {len(X_test)}"
)


model = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            LogisticRegression(
                C=BEST_C,
                max_iter=2000
            )
        )
    ]
)


# ============================================================
# TRAIN ON ALL DEVELOPMENT DATA
# ============================================================

model.fit(
    X_train,
    y_train
)

print(
    "\nFinal model trained successfully."
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

print("\nGenerating test predictions...")

test_probability = model.predict_proba(
    X_test
)[:, 1]

test_prediction = (
    test_probability >= threshold
).astype(int)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    test_prediction
)

balanced_accuracy = (
    balanced_accuracy_score(
        y_test,
        test_prediction
    )
)

precision = precision_score(
    y_test,
    test_prediction,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_prediction,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_prediction,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    test_probability
)

average_precision = (
    average_precision_score(
        y_test,
        test_probability
    )
)

brier = brier_score_loss(
    y_test,
    test_probability
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_prediction,
    labels=[0, 1]
).ravel()


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(
    f"\nThreshold           : {threshold:.2f}"
)

print(
    f"Accuracy            : {accuracy:.4f}"
)

print(
    f"Balanced Accuracy   : "
    f"{balanced_accuracy:.4f}"
)

print(
    f"Precision           : {precision:.4f}"
)

print(
    f"Recall              : {recall:.4f}"
)

print(
    f"F1 Score            : {f1:.4f}"
)

print(
    f"ROC-AUC             : {roc_auc:.4f}"
)

print(
    f"PR-AUC              : {average_precision:.4f}"
)

print(
    f"Brier Score         : {brier:.4f}"
)


print("\nConfusion Matrix:")

print(
    f"True Negatives      : {tn}"
)

print(
    f"False Positives     : {fp}"
)

print(
    f"False Negatives     : {fn}"
)

print(
    f"True Positives      : {tp}"
)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\nPrediction distribution:")

print(
    pd.Series(
        test_prediction,
        name="predicted_class"
    ).value_counts()
    .sort_index()
)


print("\nActual distribution:")

print(
    y_test.value_counts()
    .sort_index()
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        test_prediction,
        digits=4,
        zero_division=0
    )
)


# ============================================================
# SAVE MEMBER PREDICTIONS
# ============================================================

prediction_df = test_df[
    [
        "member_id",
        "base_profile_id",
        "plan_key",
        TARGET_COLUMN
    ]
].copy()

prediction_df[
    "predicted_probability"
] = test_probability

prediction_df[
    "predicted_class"
] = test_prediction

prediction_df[
    "threshold"
] = threshold


prediction_output = (
    OUTPUT_DIR /
    "final_test_predictions.csv"
)

prediction_df.to_csv(
    prediction_output,
    index=False
)


# ============================================================
# SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame([
    {
        "model": "Logistic Regression",
        "C": BEST_C,
        "threshold": threshold,
        "test_rows": len(test_df),
        "test_profiles": test_df[
            GROUP_COLUMN
        ].nunique(),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": average_precision,
        "brier_score": brier,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    }
])


metrics_output = (
    OUTPUT_DIR /
    "final_test_metrics.csv"
)

metrics_df.to_csv(
    metrics_output,
    index=False
)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION COMPLETED")
print("=" * 70)

print(
    "\nSaved predictions:"
)

print(
    f"  {prediction_output}"
)

print(
    "\nSaved metrics:"
)

print(
    f"  {metrics_output}"
)

print(
    "\nThe test set was evaluated exactly once "
    "using the locked model and threshold."
)