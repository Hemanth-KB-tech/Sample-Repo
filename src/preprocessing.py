from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def create_logistic_preprocessor():
    """
    Preprocessing for Logistic Regression.

    Missing-value handling is included for pipeline safety,
    although the current validated dataset has zero missing values.
    """

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )


def create_tree_preprocessor():
    """
    Preprocessing for Decision Tree.

    Scaling is not required for tree-based models.
    """

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]
    )


def create_forest_preprocessor():
    """
    Preprocessing for Random Forest.

    Scaling is not required for Random Forest.
    """

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]
    )