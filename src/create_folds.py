from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/ml_adherence_training_data_mvp_v2_3.csv"
)

SPLIT_PATH = Path(
    "artifacts/splits/fixed_group_split.csv"
)

OUTPUT_DIR = Path("artifacts/splits")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "non_adherent"
GROUP_COLUMN = "base_profile_id"

N_SPLITS = 5
RANDOM_STATE = 2026


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 4 - STRATIFIED GROUP K-FOLD CREATION")
print("=" * 70)

print("\nLoading original dataset...")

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

print("Original dataset loaded.")


# ============================================================
# LOAD FIXED SPLIT
# ============================================================

print("\nLoading fixed split...")

split_df = pd.read_csv(
    SPLIT_PATH,
    dtype={
        "member_id": "string",
        "base_profile_id": "string",
        "plan_key": "string",
        "partition": "string",
    }
)

print("Fixed split loaded.")


# ============================================================
# MERGE PARTITION INFORMATION
# ============================================================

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
# DEVELOPMENT DATA ONLY
# ============================================================

development_df = df[
    df["partition"] == "development"
].copy()

print(
    f"\nDevelopment rows: "
    f"{len(development_df)}"
)

print(
    f"Development profiles: "
    f"{development_df[GROUP_COLUMN].nunique()}"
)


assert len(development_df) == 2400
assert development_df[GROUP_COLUMN].nunique() == 800


# ============================================================
# CREATE STRATIFIED GROUP FOLDS
# ============================================================

print("\nCreating 5-fold StratifiedGroupKFold...")

X = development_df.drop(
    columns=[TARGET_COLUMN]
)

y = development_df[TARGET_COLUMN].astype(int)

groups = development_df[GROUP_COLUMN]


cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ============================================================
# ASSIGN FOLDS
# ============================================================

development_df["cv_fold"] = -1

for fold, (train_idx, validation_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    development_df.loc[
        development_df.index[validation_idx],
        "cv_fold"
    ] = fold


# ============================================================
# VALIDATE FOLD ASSIGNMENT
# ============================================================

print("\n" + "=" * 70)
print("FOLD VALIDATION")
print("=" * 70)


# ------------------------------------------------------------
# Check all rows received a fold
# ------------------------------------------------------------

unassigned = (
    development_df["cv_fold"] == -1
).sum()

print(
    f"\nUnassigned rows: {unassigned}"
)

assert unassigned == 0


# ------------------------------------------------------------
# Fold summary
# ------------------------------------------------------------

fold_summary = (
    development_df
    .groupby("cv_fold")
    .agg(
        rows=("member_id", "count"),
        profiles=(GROUP_COLUMN, "nunique"),
        non_adherent=(
            TARGET_COLUMN,
            "sum"
        )
    )
)

fold_summary["adherent"] = (
    fold_summary["rows"]
    - fold_summary["non_adherent"]
)

fold_summary["non_adherent_rate"] = (
    fold_summary["non_adherent"]
    / fold_summary["rows"]
)

print("\nFold summary:")
print(fold_summary)


# ------------------------------------------------------------
# Check profiles are not split across folds
# ------------------------------------------------------------

profile_fold_counts = (
    development_df
    .groupby(GROUP_COLUMN)["cv_fold"]
    .nunique()
)

profiles_in_multiple_folds = (
    profile_fold_counts > 1
).sum()

print(
    f"\nProfiles appearing in multiple folds: "
    f"{profiles_in_multiple_folds}"
)

assert profiles_in_multiple_folds == 0


# ------------------------------------------------------------
# Check exactly 3 rows per profile
# ------------------------------------------------------------

profile_row_counts = (
    development_df
    .groupby(GROUP_COLUMN)
    .size()
)

invalid_profiles = (
    profile_row_counts != 3
).sum()

print(
    f"Profiles without exactly 3 rows: "
    f"{invalid_profiles}"
)

assert invalid_profiles == 0


# ============================================================
# SAVE FOLD ASSIGNMENTS
# ============================================================

fold_assignment = development_df[
    [
        "member_id",
        "base_profile_id",
        "plan_key",
        "non_adherent",
        "cv_fold"
    ]
].copy()

output_path = (
    OUTPUT_DIR
    / "development_cv_fold_assignments.csv"
)

fold_assignment.to_csv(
    output_path,
    index=False
)


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("CROSS-VALIDATION FOLDS CREATED SUCCESSFULLY")
print("=" * 70)

print(
    f"\nNumber of folds : {N_SPLITS}"
)

print(
    f"Random state    : {RANDOM_STATE}"
)

print(
    "\nSaved:"
)

print(
    f"  {output_path}"
)

print(
    "\nTest data was NOT used for fold creation."
)

print(
    "\nFold assignments must remain fixed "
    "for all candidate models."
)