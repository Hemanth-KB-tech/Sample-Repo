from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/ml_adherence_training_data_mvp_v2_3.csv"
)

FIGURE_DIR = Path("outputs/figures")
METRICS_DIR = Path("outputs/metrics")

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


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

PLAN_COLUMN = "plan_key"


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
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 2 - EXPLORATORY DATA ANALYSIS")
print("=" * 70)

print("\nLoading dataset...")

df = pd.read_csv(
    DATA_PATH,
    dtype={column: "string" for column in TEXT_COLUMNS}
)

print("Dataset loaded successfully.")


# ============================================================
# 2.1 BASIC DATASET INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("2.1 DATASET OVERVIEW")
print("=" * 70)

print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")

print("\nColumn names:")
for column in df.columns:
    print(f"  - {column}")


# ============================================================
# 2.2 DATA TYPES
# ============================================================

print("\n" + "=" * 70)
print("2.2 DATA TYPES")
print("=" * 70)

print(df.dtypes)


# ============================================================
# 2.3 MISSING VALUE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("2.3 MISSING VALUE ANALYSIS")
print("=" * 70)

missing_summary = pd.DataFrame({
    "missing_count": df.isnull().sum(),
    "missing_percentage": (
        df.isnull().mean() * 100
    )
})

print(missing_summary)

missing_summary.to_csv(
    METRICS_DIR / "missing_value_summary.csv"
)


# ============================================================
# 2.4 DUPLICATE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("2.4 DUPLICATE ANALYSIS")
print("=" * 70)

duplicate_rows = df.duplicated().sum()
duplicate_member_ids = df["member_id"].duplicated().sum()

print(f"Duplicate rows       : {duplicate_rows}")
print(f"Duplicate member IDs : {duplicate_member_ids}")


# ============================================================
# 2.5 TARGET DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("2.5 TARGET DISTRIBUTION")
print("=" * 70)

target_counts = (
    df[TARGET_COLUMN]
    .value_counts()
    .sort_index()
)

target_percentages = (
    df[TARGET_COLUMN]
    .value_counts(normalize=True)
    .sort_index()
    * 100
)

target_summary = pd.DataFrame({
    "count": target_counts,
    "percentage": target_percentages
})

print(target_summary)

target_summary.to_csv(
    METRICS_DIR / "target_distribution.csv"
)


# ------------------------------------------------------------
# Target plot
# ------------------------------------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x=TARGET_COLUMN
)

plt.title("Target Distribution")
plt.xlabel("Non-Adherent")
plt.ylabel("Number of Scenarios")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "01_target_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# 2.6 DESCRIPTIVE STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("2.6 DESCRIPTIVE STATISTICS")
print("=" * 70)

descriptive_stats = df[FEATURE_COLUMNS].describe().T

print(descriptive_stats)

descriptive_stats.to_csv(
    METRICS_DIR / "descriptive_statistics.csv"
)


# ============================================================
# 2.7 FEATURE DISTRIBUTIONS
# ============================================================

print("\n" + "=" * 70)
print("2.7 FEATURE DISTRIBUTIONS")
print("=" * 70)

print("Generating feature distribution plots...")

for feature in FEATURE_COLUMNS:

    plt.figure(figsize=(7, 5))

    sns.histplot(
        data=df,
        x=feature,
        kde=True
    )

    plt.title(f"Distribution of {feature}")
    plt.xlabel(feature)
    plt.ylabel("Frequency")

    plt.tight_layout()

    safe_name = feature.replace("/", "_")

    plt.savefig(
        FIGURE_DIR / f"distribution_{safe_name}.png",
        dpi=300
    )

    plt.close()

print(
    f"Generated {len(FEATURE_COLUMNS)} feature distribution plots."
)


# ============================================================
# 2.8 BOXPLOT / OUTLIER ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("2.8 OUTLIER ANALYSIS")
print("=" * 70)

outlier_results = []

for feature in FEATURE_COLUMNS:

    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outlier_count = (
        (df[feature] < lower_bound)
        | (df[feature] > upper_bound)
    ).sum()

    outlier_percentage = (
        outlier_count / len(df) * 100
    )

    outlier_results.append({
        "feature": feature,
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "outlier_count": outlier_count,
        "outlier_percentage": outlier_percentage
    })


outlier_df = pd.DataFrame(outlier_results)

print(outlier_df)

outlier_df.to_csv(
    METRICS_DIR / "outlier_analysis.csv",
    index=False
)


# ------------------------------------------------------------
# Combined boxplot
# ------------------------------------------------------------

plt.figure(
    figsize=(16, 8)
)

sns.boxplot(
    data=df[FEATURE_COLUMNS],
    orient="h"
)

plt.title("Feature Outlier Analysis")
plt.xlabel("Value")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "02_feature_boxplots.png",
    dpi=300
)

plt.close()


# ============================================================
# 2.9 CORRELATION ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("2.9 CORRELATION ANALYSIS")
print("=" * 70)

correlation_columns = (
    FEATURE_COLUMNS
    + [TARGET_COLUMN]
)

correlation_matrix = (
    df[correlation_columns]
    .corr()
)

print(correlation_matrix)

correlation_matrix.to_csv(
    METRICS_DIR / "correlation_matrix.csv"
)


# ------------------------------------------------------------
# Correlation heatmap
# ------------------------------------------------------------

plt.figure(
    figsize=(14, 11)
)

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title(
    "Feature and Target Correlation Matrix"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "03_correlation_heatmap.png",
    dpi=300
)

plt.close()


# ============================================================
# 2.10 FEATURE VS TARGET ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("2.10 FEATURE VS TARGET ANALYSIS")
print("=" * 70)

target_feature_summary = []

for feature in FEATURE_COLUMNS:

    grouped = (
        df.groupby(TARGET_COLUMN)[feature]
        .agg(
            [
                "mean",
                "median",
                "std",
                "min",
                "max"
            ]
        )
    )

    print(f"\n--- {feature} ---")
    print(grouped)

    for target_value in grouped.index:

        target_feature_summary.append({
            "feature": feature,
            "target": target_value,
            "mean": grouped.loc[target_value, "mean"],
            "median": grouped.loc[target_value, "median"],
            "std": grouped.loc[target_value, "std"],
            "min": grouped.loc[target_value, "min"],
            "max": grouped.loc[target_value, "max"]
        })


target_feature_df = pd.DataFrame(
    target_feature_summary
)

target_feature_df.to_csv(
    METRICS_DIR / "feature_target_summary.csv",
    index=False
)


# ------------------------------------------------------------
# Boxplots by target
# ------------------------------------------------------------

for feature in FEATURE_COLUMNS:

    plt.figure(figsize=(7, 5))

    sns.boxplot(
        data=df,
        x=TARGET_COLUMN,
        y=feature
    )

    plt.title(
        f"{feature} by Adherence Outcome"
    )

    plt.xlabel(
        "Non-Adherent (0 = Adherent, 1 = Non-Adherent)"
    )

    plt.ylabel(feature)

    plt.tight_layout()

    safe_name = feature.replace("/", "_")

    plt.savefig(
        FIGURE_DIR / f"target_{safe_name}.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 2.11 PLAN-LEVEL ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("2.11 PLAN-LEVEL ANALYSIS")
print("=" * 70)

plan_summary = (
    df.groupby(PLAN_COLUMN)[TARGET_COLUMN]
    .agg(
        scenarios="count",
        non_adherent="sum",
        non_adherent_rate="mean"
    )
)

plan_summary["non_adherent_rate"] *= 100

print(plan_summary)

plan_summary.to_csv(
    METRICS_DIR / "plan_target_summary.csv"
)


# ------------------------------------------------------------
# Plan target plot
# ------------------------------------------------------------

plt.figure(
    figsize=(9, 5)
)

sns.barplot(
    data=df,
    x=PLAN_COLUMN,
    y=TARGET_COLUMN,
    errorbar=None
)

plt.title(
    "Non-Adherence Rate by Plan"
)

plt.xlabel("Plan")
plt.ylabel("Non-Adherence Rate")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "04_plan_non_adherence_rate.png",
    dpi=300
)

plt.close()


# ============================================================
# 2.12 PLAN-WISE FEATURE MEANS
# ============================================================

print("\n" + "=" * 70)
print("2.12 PLAN-WISE FEATURE ANALYSIS")
print("=" * 70)

plan_feature_means = (
    df.groupby(PLAN_COLUMN)[FEATURE_COLUMNS]
    .mean()
)

print(plan_feature_means)

plan_feature_means.to_csv(
    METRICS_DIR / "plan_feature_means.csv"
)


# ============================================================
# 2.13 TARGET-WISE FEATURE MEANS
# ============================================================

print("\n" + "=" * 70)
print("2.13 TARGET-WISE FEATURE MEANS")
print("=" * 70)

target_feature_means = (
    df.groupby(TARGET_COLUMN)[FEATURE_COLUMNS]
    .mean()
)

print(target_feature_means)

target_feature_means.to_csv(
    METRICS_DIR / "target_feature_means.csv"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("EDA COMPLETED")
print("=" * 70)

print("\nGenerated files:")
print("\nFigures:")
for file in sorted(FIGURE_DIR.glob("*.png")):
    print(f"  - {file}")

print("\nMetrics:")
for file in sorted(METRICS_DIR.glob("*.csv")):
    print(f"  - {file}")

print("\nEDA completed successfully.")