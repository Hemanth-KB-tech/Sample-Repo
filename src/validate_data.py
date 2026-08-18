from pathlib import Path
import hashlib
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/ml_adherence_training_data_mvp_v2_3.csv"
)

EXPECTED_ROWS = 3000
EXPECTED_COLUMNS = 20

TARGET_COLUMN = "non_adherent"
GROUP_COLUMN = "base_profile_id"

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


TEXT_COLUMNS = [
    "member_id",
    "base_profile_id",
    "contract_id",
    "plan_id",
    "segment_id",
    "plan_key",
    "generation_version",
]


# ============================================================
# FILE HASH
# ============================================================

def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# MAIN VALIDATION
# ============================================================

def main():

    print("=" * 70)
    print("DATASET VALIDATION")
    print("=" * 70)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    print("\nLoading dataset...")

    df = pd.read_csv(
        DATA_PATH,
        dtype={column: "string" for column in TEXT_COLUMNS}
    )

    print("Dataset loaded successfully.")

    # --------------------------------------------------------
    # Basic shape
    # --------------------------------------------------------

    print("\nDataset shape:")
    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    assert df.shape[0] == EXPECTED_ROWS, \
        "Row count does not match expected value."

    assert df.shape[1] == EXPECTED_COLUMNS, \
        "Column count does not match expected value."

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    required_columns = (
        FEATURE_COLUMNS
        + [TARGET_COLUMN, GROUP_COLUMN]
        + TEXT_COLUMNS
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print("\nRequired columns: PASS")

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    missing_count = df.isnull().sum().sum()

    print(f"\nMissing cells: {missing_count}")

    assert missing_count == 0, \
        "Dataset contains missing values."

    # --------------------------------------------------------
    # Duplicate member IDs
    # --------------------------------------------------------

    duplicate_member_ids = df["member_id"].duplicated().sum()

    print(f"Duplicate member IDs: {duplicate_member_ids}")

    assert duplicate_member_ids == 0, \
        "Duplicate member IDs detected."

    # --------------------------------------------------------
    # Target distribution
    # --------------------------------------------------------

    print("\nTarget distribution:")

    target_counts = df[TARGET_COLUMN].value_counts().sort_index()

    print(target_counts)

    assert set(target_counts.index) == {0, 1}, \
        "Target must contain classes 0 and 1."

    assert target_counts[0] == 1500, \
        "Unexpected class 0 count."

    assert target_counts[1] == 1500, \
        "Unexpected class 1 count."

    # --------------------------------------------------------
    # Base profiles
    # --------------------------------------------------------

    unique_profiles = df[GROUP_COLUMN].nunique()

    print(f"\nUnique base profiles: {unique_profiles}")

    assert unique_profiles == 1000, \
        "Expected exactly 1000 base profiles."

    profile_plan_counts = (
        df.groupby(GROUP_COLUMN)
        .size()
    )

    invalid_profiles = (
        profile_plan_counts != 3
    ).sum()

    print(
        f"Profiles without exactly 3 plan rows: "
        f"{invalid_profiles}"
    )

    assert invalid_profiles == 0, \
        "Every base profile must have exactly 3 rows."

    # --------------------------------------------------------
    # Plan distribution
    # --------------------------------------------------------

    print("\nPlan distribution:")

    print(
        df["plan_key"]
        .value_counts()
        .sort_index()
    )

    # --------------------------------------------------------
    # Feature check
    # --------------------------------------------------------

    print("\nApproved model features:")

    for feature in FEATURE_COLUMNS:
        print(f"  ✓ {feature}")

    # --------------------------------------------------------
    # SHA-256
    # --------------------------------------------------------

    file_hash = calculate_sha256(DATA_PATH)

    print("\nSHA-256:")
    print(file_hash)

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("VALIDATION PASSED")
    print("=" * 70)
    print("Dataset is valid and ready for use.")

if __name__ == "__main__":
    main()