from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.model_selection import StratifiedGroupKFold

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


# ============================================================
# HYPERPARAMETERS
# ============================================================

N_ESTIMATORS_VALUES = [
    200,
    400
]

MAX_DEPTH_VALUES = [
    4,
    6,
    8,
    None
]

MIN_SAMPLES_LEAF_VALUES = [
    5,
    10,
    20
]


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 8 - RANDOM FOREST")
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
# LOAD FIXED CV FOLDS
# ============================================================

print("\nLoading fixed CV fold assignments...")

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


# Only development data
df = df[
    df["cv_fold"].notna()
].copy()


print(
    f"\nDevelopment rows : {len(df)}"
)

print(
    f"Development profiles : "
    f"{df[GROUP_COLUMN].nunique()}"
)


# ============================================================
# DATA
# ============================================================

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
# STORAGE
# ============================================================

all_results = []


# ============================================================
# HYPERPARAMETER SEARCH
# ============================================================

for n_estimators in N_ESTIMATORS_VALUES:

    for max_depth in MAX_DEPTH_VALUES:

        for min_samples_leaf in MIN_SAMPLES_LEAF_VALUES:

            print("\n" + "=" * 70)

            print(
                f"Testing "
                f"n_estimators={n_estimators}, "
                f"max_depth={max_depth}, "
                f"min_samples_leaf={min_samples_leaf}"
            )

            print("=" * 70)


            fold_results = []


            # ------------------------------------------------
            # CROSS VALIDATION
            # ------------------------------------------------

            for fold, (train_idx, validation_idx) in enumerate(
                cv.split(X, y, groups),
                start=1
            ):

                X_train = X.iloc[train_idx]
                X_valid = X.iloc[validation_idx]

                y_train = y.iloc[train_idx]
                y_valid = y.iloc[validation_idx]


                # --------------------------------------------
                # PIPELINE
                # --------------------------------------------

                model = Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="median"
                            )
                        ),
                        (
                            "classifier",
                            RandomForestClassifier(
                                n_estimators=n_estimators,
                                max_depth=max_depth,
                                min_samples_leaf=min_samples_leaf,
                                random_state=RANDOM_STATE,
                                n_jobs=-1
                            )
                        )
                    ]
                )


                # --------------------------------------------
                # TRAIN
                # --------------------------------------------

                model.fit(
                    X_train,
                    y_train
                )


                # --------------------------------------------
                # PREDICTIONS
                # --------------------------------------------

                predictions = model.predict(
                    X_valid
                )

                probabilities = model.predict_proba(
                    X_valid
                )[:, 1]


                # --------------------------------------------
                # METRICS
                # --------------------------------------------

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


                fold_results.append({
                    "n_estimators": n_estimators,
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "fold": fold,
                    "accuracy": accuracy,
                    "balanced_accuracy": balanced_accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "roc_auc": roc_auc,
                    "average_precision": average_precision,
                    "brier_score": brier
                })


                print(
                    f"Fold {fold} | "
                    f"Accuracy={accuracy:.4f} | "
                    f"F1={f1:.4f} | "
                    f"ROC-AUC={roc_auc:.4f}"
                )


            all_results.extend(
                fold_results
            )


# ============================================================
# RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    all_results
)


# ============================================================
# AGGREGATED RESULTS
# ============================================================

summary_df = (
    results_df
    .groupby(
        [
            "n_estimators",
            "max_depth",
            "min_samples_leaf"
        ]
    )
    .agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),

        mean_balanced_accuracy=(
            "balanced_accuracy",
            "mean"
        ),

        mean_precision=(
            "precision",
            "mean"
        ),

        mean_recall=(
            "recall",
            "mean"
        ),

        mean_f1=(
            "f1",
            "mean"
        ),

        mean_roc_auc=(
            "roc_auc",
            "mean"
        ),

        mean_average_precision=(
            "average_precision",
            "mean"
        ),

        mean_brier_score=(
            "brier_score",
            "mean"
        )
    )
    .reset_index()
)


# ============================================================
# SORT BY ROC-AUC
# ============================================================

summary_df = summary_df.sort_values(
    by="mean_roc_auc",
    ascending=False
)


# ============================================================
# DISPLAY SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("RANDOM FOREST CV SUMMARY")
print("=" * 70)

print(
    summary_df.to_string(
        index=False
    )
)


# ============================================================
# BEST MODEL
# ============================================================

best_row = summary_df.iloc[0]

best_n_estimators = (
    best_row["n_estimators"]
)

best_max_depth = (
    best_row["max_depth"]
)

best_min_samples_leaf = (
    best_row["min_samples_leaf"]
)


print("\n" + "=" * 70)
print("BEST RANDOM FOREST")
print("=" * 70)

print(
    f"Best n_estimators     : "
    f"{best_n_estimators}"
)

print(
    f"Best max_depth        : "
    f"{best_max_depth}"
)

print(
    f"Best min_samples_leaf : "
    f"{best_min_samples_leaf}"
)

print(
    f"Mean Accuracy         : "
    f"{best_row['mean_accuracy']:.4f}"
)

print(
    f"Mean Balanced Acc.    : "
    f"{best_row['mean_balanced_accuracy']:.4f}"
)

print(
    f"Mean Precision        : "
    f"{best_row['mean_precision']:.4f}"
)

print(
    f"Mean Recall           : "
    f"{best_row['mean_recall']:.4f}"
)

print(
    f"Mean F1               : "
    f"{best_row['mean_f1']:.4f}"
)

print(
    f"Mean ROC-AUC          : "
    f"{best_row['mean_roc_auc']:.4f}"
)

print(
    f"Mean PR-AUC           : "
    f"{best_row['mean_average_precision']:.4f}"
)

print(
    f"Mean Brier Score      : "
    f"{best_row['mean_brier_score']:.4f}"
)


# ============================================================
# SAVE RESULTS
# ============================================================

fold_output = (
    OUTPUT_DIR
    / "random_forest_cv_results.csv"
)

summary_output = (
    OUTPUT_DIR
    / "random_forest_cv_summary.csv"
)

results_df.to_csv(
    fold_output,
    index=False
)

summary_df.to_csv(
    summary_output,
    index=False
)


print("\nSaved:")

print(
    f"  {fold_output}"
)

print(
    f"  {summary_output}"
)