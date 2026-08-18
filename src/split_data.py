from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/ml_adherence_training_data_mvp_v2_3.csv"
)

OUTPUT_DIR = Path("artifacts/splits")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_COLUMN = "base_profile_id"

RANDOM_STATE = 2026

TEST_PROFILE_COUNT = 200


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 3 - FIXED GROUPED TRAIN / TEST SPLIT")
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
# CHECK UNIQUE PROFILES
# ============================================================

profiles = df[GROUP_COLUMN].drop_duplicates()

print(f"\nTotal base profiles: {len(profiles)}")

assert len(profiles) == 1000, (
    "Expected exactly 1000 base profiles."
)


# ============================================================
# CREATE FIXED PROFILE SPLIT
# ============================================================

development_profiles, test_profiles = train_test_split(
    profiles,
    test_size=TEST_PROFILE_COUNT,
    random_state=RANDOM_STATE,
    shuffle=True
)


# ============================================================
# SORT FOR REPRODUCIBILITY
# ============================================================

development_profiles = (
    pd.Series(development_profiles)
    .sort_values()
    .reset_index(drop=True)
)

test_profiles = (
    pd.Series(test_profiles)
    .sort_values()
    .reset_index(drop=True)
)


# ============================================================
# CREATE ROW-LEVEL PARTITION
# ============================================================

df["partition"] = df[GROUP_COLUMN].isin(
    set(test_profiles)
).map({
    True: "test",
    False: "development"
})


# ============================================================
# SPLIT DATA
# ============================================================

development_df = df[
    df["partition"] == "development"
].copy()

test_df = df[
    df["partition"] == "test"
].copy()


# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("SPLIT VALIDATION")
print("=" * 70)

print(
    f"\nDevelopment profiles : "
    f"{development_df[GROUP_COLUMN].nunique()}"
)

print(
    f"Test profiles        : "
    f"{test_df[GROUP_COLUMN].nunique()}"
)

print(
    f"\nDevelopment rows : "
    f"{len(development_df)}"
)

print(
    f"Test rows        : "
    f"{len(test_df)}"
)


# ------------------------------------------------------------
# Expected sizes
# ------------------------------------------------------------

assert (
    development_df[GROUP_COLUMN].nunique() == 800
), "Development set must contain 800 profiles."

assert (
    test_df[GROUP_COLUMN].nunique() == 200
), "Test set must contain 200 profiles."

assert (
    len(development_df) == 2400
), "Development set must contain 2400 rows."

assert (
    len(test_df) == 600
), "Test set must contain 600 rows."


# ------------------------------------------------------------
# Profile overlap
# ------------------------------------------------------------

development_set = set(
    development_df[GROUP_COLUMN]
)

test_set = set(
    test_df[GROUP_COLUMN]
)

overlap = development_set.intersection(
    test_set
)

print(
    f"\nProfile overlap: {len(overlap)}"
)

assert len(overlap) == 0, (
    "Profile leakage detected."
)


# ------------------------------------------------------------
# Three rows per profile
# ------------------------------------------------------------

development_counts = (
    development_df
    .groupby(GROUP_COLUMN)
    .size()
)

test_counts = (
    test_df
    .groupby(GROUP_COLUMN)
    .size()
)

assert (
    (development_counts == 3).all()
), "Development profiles must have exactly 3 plan rows."

assert (
    (test_counts == 3).all()
), "Test profiles must have exactly 3 plan rows."


# ============================================================
# TARGET DISTRIBUTION
# ============================================================

print("\nDevelopment target distribution:")

print(
    development_df["non_adherent"]
    .value_counts()
    .sort_index()
)

print("\nTest target distribution:")

print(
    test_df["non_adherent"]
    .value_counts()
    .sort_index()
)


# ============================================================
# SAVE SPLIT ASSIGNMENTS
# ============================================================

split_assignment = df[
    [
        "member_id",
        "base_profile_id",
        "plan_key",
        "partition"
    ]
].copy()

split_assignment.to_csv(
    OUTPUT_DIR / "fixed_group_split.csv",
    index=False
)


# Save profile assignments separately

profile_assignment = pd.DataFrame({
    "base_profile_id": pd.concat(
        [
            development_profiles,
            test_profiles
        ],
        ignore_index=True
    ),
    "partition": (
        ["development"] * len(development_profiles)
        + ["test"] * len(test_profiles)
    )
})

profile_assignment.to_csv(
    OUTPUT_DIR / "fixed_profile_assignments.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FIXED GROUPED SPLIT CREATED SUCCESSFULLY")
print("=" * 70)

print("\nDevelopment:")
print("  Profiles : 800")
print("  Rows     : 2400")

print("\nTest:")
print("  Profiles : 200")
print("  Rows     : 600")

print("\nProfile overlap: 0")

print("\nSaved files:")

print(
    "  artifacts/splits/fixed_group_split.csv"
)

print(
    "  artifacts/splits/fixed_profile_assignments.csv"
)

print("\nRandom state:", RANDOM_STATE)

print("\nThis split must NOT be regenerated or changed.")