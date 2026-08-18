from pathlib import Path

import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from model_config import (
    DATA_PATH,
    CV_FOLD_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    GROUP_COLUMN,
    RANDOM_STATE,
    N_SPLITS,
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 5 - DUMMY BASELINE")
print("=" * 70)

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


# ============================================================
# LOAD FIXED FOLD ASSIGNMENTS
# ============================================================

fold_df = pd.read_csv(
    CV_FOLD_PATH,
    dtype={
        "member_id": "string",
        "base_profile_id": "string",
        "plan_key": "string",
    }
)

fold_df = fold_df[
    [
        "member_id",
        "cv_fold"
    ]
]


# ============================================================
# MERGE FOLDS
# ============================================================

df = df.merge(
    fold_df,
    on="member_id",
    how="inner",
    validate="one_to_one"
)


# Only development rows
df = df[
    df["cv_fold"].notna()
].copy()


X = df[FEATURE_COLUMNS]

y = df[TARGET_COLUMN].astype(int)

groups = df[GROUP_COLUMN]


# ============================================================
# CROSS VALIDATION
# ============================================================

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ============================================================
# MODEL
# ============================================================

model = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            DummyClassifier(
                strategy="prior"
            )
        )
    ]
)


# ============================================================
# STORAGE
# ============================================================

results = []


# ============================================================
# CROSS VALIDATION
# ============================================================

for fold, (train_idx, validation_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    X_train = X.iloc[train_idx]
    X_valid = X.iloc[validation_idx]

    y_train = y.iloc[train_idx]
    y_valid = y.iloc[validation_idx]

    print(
        f"\nFold {fold}"
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_valid
    )

    probabilities = model.predict_proba(
        X_valid
    )[:, 1]


    accuracy = accuracy_score(
        y_valid,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_valid,
        predictions
    )

    precision = precision_score(
        y_valid,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_valid,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_valid,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_valid,
        probabilities
    )

    average_precision = average_precision_score(
        y_valid,
        probabilities
    )

    brier = brier_score_loss(
        y_valid,
        probabilities
    )


    print(
        f"Accuracy           : {accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy  : {balanced_accuracy:.4f}"
    )

    print(
        f"Precision          : {precision:.4f}"
    )

    print(
        f"Recall             : {recall:.4f}"
    )

    print(
        f"F1 Score           : {f1:.4f}"
    )

    print(
        f"ROC-AUC            : {roc_auc:.4f}"
    )

    print(
        f"Average Precision  : {average_precision:.4f}"
    )

    print(
        f"Brier Score        : {brier:.4f}"
    )


    results.append({
        "fold": fold,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "brier_score": brier,
    })


# ============================================================
# RESULTS
# ============================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("DUMMY BASELINE SUMMARY")
print("=" * 70)

print(
    results_df
)

print("\nMean CV metrics:")

print(
    results_df.drop(
        columns=["fold"]
    ).mean()
)


# ============================================================
# SAVE RESULTS
# ============================================================

output_path = Path(
    "artifacts/evaluations/dummy_baseline_cv.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print(
    f"\nSaved results to: {output_path}"
)