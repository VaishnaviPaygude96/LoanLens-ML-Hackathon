"""Step 5 boosting workflows for LoanLens.

Hyperparameter search is deliberately opt-in: call the search functions explicitly.
No model is trained at import time.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
    precision_score, r2_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    KFold, RandomizedSearchCV, StratifiedKFold, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from loanlens_pipeline import make_preprocessor, prepare_predictors

RANDOM_STATE = 42


def _validate_task(task: str) -> None:
    if task not in {"regression", "classification"}:
        raise ValueError("task must be 'regression' or 'classification'")


def build_adaboost(task: str, *, random_state: int = RANDOM_STATE) -> AdaBoostRegressor | AdaBoostClassifier:
    """Return an AdaBoost estimator with a shallow tree as its weak learner."""
    _validate_task(task)
    if task == "regression":
        return AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=2, min_samples_leaf=3, random_state=random_state),
            n_estimators=100, learning_rate=0.05, loss="linear", random_state=random_state,
        )
    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2, min_samples_leaf=3, random_state=random_state),
        n_estimators=100, learning_rate=0.05, algorithm="SAMME", random_state=random_state,
    )


def build_xgboost(task: str, *, random_state: int = RANDOM_STATE, early_stopping_rounds: int | None = None) -> Any:
    """Build XGBoost lazily; early stopping is configured on the estimator (XGBoost >=2)."""
    _validate_task(task)
    try:
        from xgboost import XGBClassifier, XGBRegressor
    except ImportError as exc:
        raise ImportError("Install the optional dependency with: pip install xgboost") from exc

    common = dict(
        n_estimators=500, learning_rate=0.03, max_depth=3,
        min_child_weight=3, subsample=0.85, colsample_bytree=0.85,
        reg_lambda=2.0, random_state=random_state, n_jobs=1,
        tree_method="hist",
    )
    if early_stopping_rounds is not None:
        common["early_stopping_rounds"] = early_stopping_rounds
    if task == "regression":
        return XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **common)
    return XGBClassifier(
        objective="binary:logistic", eval_metric="auc", scale_pos_weight=1.0, **common
    )


def build_boosting_pipeline(task: str, model_name: str, X_train: pd.DataFrame) -> Pipeline:
    """Build a full preprocessing + estimator pipeline; preprocessing fits within CV folds."""
    _validate_task(task)
    if model_name == "AdaBoost":
        estimator = build_adaboost(task)
    elif model_name == "XGBoost":
        estimator = build_xgboost(task)
    else:
        raise ValueError("model_name must be 'AdaBoost' or 'XGBoost'")
    return Pipeline([("preprocessor", make_preprocessor(X_train)), ("model", estimator)])


def boosting_search_space(task: str, model_name: str) -> dict[str, list[Any]]:
    """Small, bounded search spaces suitable for a later, deliberate CV run."""
    _validate_task(task)
    if model_name == "AdaBoost":
        return {
            "model__n_estimators": [50, 100, 200, 300],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.5],
            "model__estimator__max_depth": [1, 2, 3],
            "model__estimator__min_samples_leaf": [2, 3, 5],
        }
    if model_name == "XGBoost":
        return {
            "model__n_estimators": [200, 400, 600],
            "model__learning_rate": [0.02, 0.03, 0.05, 0.08],
            "model__max_depth": [2, 3, 4, 5],
            "model__min_child_weight": [1, 3, 5],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__reg_lambda": [1.0, 2.0, 5.0],
        }
    raise ValueError("model_name must be 'AdaBoost' or 'XGBoost'")


def make_search(task: str, model_name: str, X_train: pd.DataFrame, y_train: pd.Series,
                *, n_iter: int = 12, cv_splits: int = 5) -> RandomizedSearchCV:
    """Create (but do not run) randomized CV search on training data only."""
    _validate_task(task)
    if n_iter < 1 or cv_splits < 2:
        raise ValueError("n_iter must be >=1 and cv_splits must be >=2")
    pipeline = build_boosting_pipeline(task, model_name, X_train)
    if task == "regression":
        cv = KFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
        scoring = "neg_root_mean_squared_error"
    else:
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
        scoring = "roc_auc"
    return RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=boosting_search_space(task, model_name),
        n_iter=n_iter, scoring=scoring, cv=cv, random_state=RANDOM_STATE,
        n_jobs=1, refit=True, verbose=1, error_score="raise",
    )


def fit_xgboost_with_early_stopping(task: str, X_train: pd.DataFrame, y_train: pd.Series,
                                    X_valid: pd.DataFrame, y_valid: pd.Series,
                                    *, early_stopping_rounds: int = 30) -> tuple[Any, Any]:
    """Fit a train-only preprocessor and XGBoost with a transformed validation eval_set.

    This is a separate optional fit after tuning. Validation rows are transformed
    by the preprocessor fitted only on X_train; they are never used to fit it.
    """
    if early_stopping_rounds < 1:
        raise ValueError("early_stopping_rounds must be positive")
    preprocessor = make_preprocessor(X_train)
    train_ready = preprocessor.fit_transform(X_train)
    valid_ready = preprocessor.transform(X_valid)
    model = build_xgboost(task, early_stopping_rounds=early_stopping_rounds)
    model.fit(train_ready, y_train, eval_set=[(valid_ready, y_valid)], verbose=False)
    return preprocessor, model


def regression_metrics(y_true: Any, prediction: Any) -> dict[str, float]:
    """Metrics for interest-rate regression."""
    return {
        "MAE": float(mean_absolute_error(y_true, prediction)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "R2": float(r2_score(y_true, prediction)),
    }


def classification_metrics(y_true: Any, probability: Any, threshold: float = 0.5) -> dict[str, float]:
    """Metrics for default-risk classification; ROC-AUC uses probabilities."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    probability = np.asarray(probability, dtype=float).reshape(-1)
    predicted = (probability >= threshold).astype(int)
    return {
        "ROC_AUC": float(roc_auc_score(y_true, probability)),
        "Accuracy": float(accuracy_score(y_true, predicted)),
        "Precision": float(precision_score(y_true, predicted, zero_division=0)),
        "Recall": float(recall_score(y_true, predicted, zero_division=0)),
        "F1": float(f1_score(y_true, predicted, zero_division=0)),
        "threshold": float(threshold),
    }


def load_boosting_data(root: str = ".") -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load cleaned repository data and create leakage-free predictors for both targets."""
    from pathlib import Path
    root_path = Path(root)
    train = pd.read_csv(root_path / "data/processed/loanlens_train_clean.csv")
    X = prepare_predictors(train)
    return X, train["interest_rate"].astype(float), train["default_12m"].astype(int), train


def make_holdout(X: pd.DataFrame, y: pd.Series, task: str):
    """Deterministic holdout; stratify classification to preserve the rare default class."""
    _validate_task(task)
    return train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE,
        stratify=y if task == "classification" else None,
    )
