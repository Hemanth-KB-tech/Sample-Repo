from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/ml_adherence_training_data_mvp_v2_3.csv"
)

CV_FOLD_PATH = Path(
    "artifacts/splits/development_cv_fold_assignments.csv"
)

OUTPUT_DIR = Path(
    "artifacts/evaluations"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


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

RANDOM_STATE = 2026

N_SPLITS = 5

BEST_C = 1.0


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 10 - OUT-OF-FOLD PREDICTIONS")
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
# LOAD FIXED FOLDS
# ============================================================

print("\nLoading fixed CV assignments...")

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
# MERGE FOLD INFORMATION
# ============================================================

df = df.merge(
    fold_df,
    on="member_id",
    how="inner",
    validate="one_to_one"
)

df = df[
    df["cv_fold"].notna()
].copy()

df["cv_fold"] = df["cv_fold"].astype(int)


print(
    f"\nDevelopment rows : {len(df)}"
)

print(
    f"Development profiles : "
    f"{df[GROUP_COLUMN].nunique()}"
)


# ============================================================
# SORT BY MEMBER ID
# ============================================================

df = df.sort_values(
    "member_id"
).reset_index(drop=True)


# ============================================================
# PREPARE DATA
# ============================================================

X = df[FEATURE_COLUMNS]

y = df[TARGET_COLUMN].astype(int)

groups = df[GROUP_COLUMN]


# ============================================================
# CREATE CV
# ============================================================

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ============================================================
# OOF ARRAYS
# ============================================================

oof_probability = np.full(
    len(df),
    np.nan
)

oof_prediction = np.full(
    len(df),
    -1,
    dtype=int
)

oof_fold = np.full(
    len(df),
    -1,
    dtype=int
)


# ============================================================
# GENERATE OOF PREDICTIONS
# ============================================================

for fold, (train_idx, validation_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    print("\n" + "=" * 70)
    print(f"Processing Fold {fold}")
    print("=" * 70)

    X_train = X.iloc[train_idx]
    X_valid = X.iloc[validation_idx]

    y_train = y.iloc[train_idx]
    y_valid = y.iloc[validation_idx]


    # --------------------------------------------------------
    # Leakage-safe pipeline
    # --------------------------------------------------------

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
                    max_iter=2000,
                    random_state=RANDOM_STATE
                )
            )
        ]
    )


    # --------------------------------------------------------
    # Fit ONLY on training folds
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # Predict ONLY validation fold
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        X_valid
    )[:, 1]

    predictions = (
        probabilities >= 0.50
    ).astype(int)


    # --------------------------------------------------------
    # Store OOF predictions
    # --------------------------------------------------------

    oof_probability[
        validation_idx
    ] = probabilities

    oof_prediction[
        validation_idx
    ] = predictions

    oof_fold[
        validation_idx
    ] = fold


    print(
        f"Training rows   : {len(train_idx)}"
    )

    print(
        f"Validation rows : {len(validation_idx)}"
    )

    print(
        f"Fold {fold} completed."
    )


# ============================================================
# VALIDATE OOF COVERAGE
# ============================================================

print("\n" + "=" * 70)
print("OOF COVERAGE VALIDATION")
print("=" * 70)

missing_probabilities = np.isnan(
    oof_probability
).sum()

missing_predictions = (
    oof_prediction == -1
).sum()

missing_folds = (
    oof_fold == -1
).sum()


print(
    f"\nMissing OOF probabilities : "
    f"{missing_probabilities}"
)

print(
    f"Missing OOF predictions   : "
    f"{missing_predictions}"
)

print(
    f"Missing OOF fold IDs      : "
    f"{missing_folds}"
)


assert missing_probabilities == 0
assert missing_predictions == 0
assert missing_folds == 0


# ============================================================
# VERIFY EXACTLY ONE OOF PREDICTION PER ROW
# ============================================================

assert len(oof_probability) == len(df)

print(
    f"\nTotal OOF predictions : "
    f"{len(oof_probability)}"
)


# ============================================================
# VERIFY GROUPS ARE NOT SPLIT ACROSS OOF FOLDS
# ============================================================

profile_fold_count = (
    pd.DataFrame({
        GROUP_COLUMN: df[GROUP_COLUMN],
        "oof_fold": oof_fold
    })
    .groupby(GROUP_COLUMN)["oof_fold"]
    .nunique()
)

profiles_in_multiple_folds = (
    profile_fold_count > 1
).sum()

print(
    f"Profiles appearing in multiple OOF folds: "
    f"{profiles_in_multiple_folds}"
)

assert profiles_in_multiple_folds == 0


# ============================================================
# CREATE OOF DATASET
# ============================================================

oof_df = df[
    [
        "member_id",
        "base_profile_id",
        "plan_key",
        TARGET_COLUMN,
    ]
].copy()

oof_df["oof_fold"] = oof_fold

oof_df["oof_probability"] = oof_probability

oof_df["oof_prediction_0_50"] = oof_prediction


# ============================================================
# SORT BY PROFILE / PLAN
# ============================================================

oof_df = oof_df.sort_values(
    [
        "base_profile_id",
        "plan_key"
    ]
).reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

output_path = (
    OUTPUT_DIR /
    "logistic_regression_oof_predictions.csv"
)

oof_df.to_csv(
    output_path,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("OOF PREDICTIONS CREATED SUCCESSFULLY")
print("=" * 70)

print(
    f"\nRows saved : {len(oof_df)}"
)

print(
    f"OOF probability range : "
    f"{oof_df['oof_probability'].min():.4f} "
    f"to "
    f"{oof_df['oof_probability'].max():.4f}"
)

print(
    f"\nSaved to:"
)

print(
    f"  {output_path}"
)

print(
    "\nThese predictions will be used for "
    "threshold analysis."
)

print(
    "\nThe 600-row test set has NOT been used."
)