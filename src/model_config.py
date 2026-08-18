from pathlib import Path


# ============================================================
# DATA CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/ml_adherence_training_data_mvp_v2_3.csv"
)

FIXED_SPLIT_PATH = Path(
    "artifacts/splits/fixed_group_split.csv"
)

CV_FOLD_PATH = Path(
    "artifacts/splits/development_cv_fold_assignments.csv"
)


# ============================================================
# MODEL FEATURES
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


# ============================================================
# TARGET AND GROUP
# ============================================================

TARGET_COLUMN = "non_adherent"

GROUP_COLUMN = "base_profile_id"


# ============================================================
# RANDOM STATE
# ============================================================

RANDOM_STATE = 2026


# ============================================================
# CROSS VALIDATION
# ============================================================

N_SPLITS = 5


# ============================================================
# MODEL OUTPUT DIRECTORY
# ============================================================

MODEL_DIR = Path(
    "artifacts/models"
)

EVALUATION_DIR = Path(
    "artifacts/evaluations"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EVALUATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)