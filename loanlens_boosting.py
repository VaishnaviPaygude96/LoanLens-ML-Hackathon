"""Step 5 AdaBoost and XGBoost search/evaluation helpers for LoanLens."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from loanlens_pipeline import load_project_data, make_preprocessor, prepare_predictors

RANDOM_STATE = 42


def _validate_task(task: str) -> None:
    if task not in {"regression", "classification"}:
        raise ValueError("task must be 'regression' or 'classification'")


def build_adaboost(
    task: str,
    *,
    random_state: int = RANDOM_STATE,
) -> AdaBoostRegressor | AdaBoostClassifier:
    """Return AdaBoost with a reproducible shallow decision-tree learner."""
    _validate_task(task)
    if task == "regression":
        return AdaBoostRegressor(
            estimator=DecisionTreeRegressor(
                max_depth=2, min_samples_leaf=3, random_state=random_state
            ),
            n_estimators=100,
            learning_rate=0.05,
            loss="linear",
            random_state=random_state,
        )
    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(
            max_depth=2, min_samples_leaf=3, random_state=random_state
        ),
        n_estimators=100,
        learning_rate=0.05,
        random_state=random_state,
    )


def build_xgboost(
    task: str,
    *,
    random_state: int = RANDOM_STATE,
    early_stopping_rounds: int | None = None,
    model_params: Mapping[str, Any] | None = None,
) -> Any:
    """Build XGBoost lazily; XGBoost 2+ accepts early stopping in its constructor."""
    _validate_task(task)
    try:
        from xgboost import XGBClassifier, XGBRegressor
    except ImportError as exc:
        raise ImportError("Install xgboost from requirements.txt to use XGBoost") from exc

    common: dict[str, Any] = {
        "n_estimators": 500,
        "learning_rate": 0.03,
        "max_depth": 3,
        "min_child_weight": 3,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "random_state": random_state,
        "n_jobs": 1,
        "tree_method": "hist",
    }
    if task == "classification":
        common["scale_pos_weight"] = 1.0
    if model_params:
        common.update(dict(model_params))
    if early_stopping_rounds is not None:
        if early_stopping_rounds < 1:
            raise ValueError("early_stopping_rounds must be positive")
        common["early_stopping_rounds"] = early_stopping_rounds

    if task == "regression":
        return XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **common)
    return XGBClassifier(objective="binary:logistic", eval_metric="auc", **common)


def build_boosting_pipeline(
    task: str,
    model_name: str,
    X_train: pd.DataFrame,
    *,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Build the shared preprocessing + estimator pipeline used in CV."""
    _validate_task(task)
    if model_name == "AdaBoost":
        estimator = build_adaboost(task, random_state=random_state)
    elif model_name == "XGBoost":
        estimator = build_xgboost(task, random_state=random_state)
    else:
        raise ValueError("model_name must be 'AdaBoost' or 'XGBoost'")
    return Pipeline(
        [("preprocessor", make_preprocessor(X_train)), ("model", estimator)]
    )


def boosting_search_space(task: str, model_name: str) -> dict[str, list[Any]]:
    """Return bounded hyperparameter candidates for randomized CV search."""
    _validate_task(task)
    if model_name == "AdaBoost":
        return {
            "model__n_estimators": [50, 100, 200, 300],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.5],
            "model__estimator__max_depth": [1, 2, 3],
            "model__estimator__min_samples_leaf": [2, 3, 5],
        }
    if model_name == "XGBoost":
        space = {
            "model__n_estimators": [200, 400, 600],
            "model__learning_rate": [0.02, 0.03, 0.05, 0.08],
            "model__max_depth": [2, 3, 4, 5],
            "model__min_child_weight": [1, 3, 5],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__reg_lambda": [1.0, 2.0, 5.0],
        }
        if task == "classification":
            # Candidate weights are tuned inside the CV folds, avoiding label leakage.
            space["model__scale_pos_weight"] = [1.0, 3.0, 6.0, 10.0]
        return space
    raise ValueError("model_name must be 'AdaBoost' or 'XGBoost'")


def make_search(
    task: str,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_iter: int = 8,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> RandomizedSearchCV:
    """Create a train-only, reproducible randomized CV search without fitting it."""
    _validate_task(task)
    if n_iter < 1 or cv_splits < 2:
        raise ValueError("n_iter must be >= 1 and cv_splits must be >= 2")
    pipeline = build_boosting_pipeline(
        task, model_name, X_train, random_state=random_state
    )
    if task == "regression":
        cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
        scoring = "neg_root_mean_squared_error"
    else:
        cv = StratifiedKFold(
            n_splits=cv_splits, shuffle=True, random_state=random_state
        )
        scoring = "roc_auc"
    return RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=boosting_search_space(task, model_name),
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        random_state=random_state,
        n_jobs=1,
        # XGBoost is refit below with a separate early-stopping split.
        refit=(model_name == "AdaBoost"),
        verbose=1,
        error_score="raise",
    )


def fit_xgboost_with_early_stopping(
    task: str,
    best_params: Mapping[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    early_stopping_rounds: int = 30,
    validation_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> tuple[Any, Any, int]:
    """Refit tuned XGBoost using an inner early-stop split from outer training only.

    The outer validation rows are never passed to ``eval_set``. The preprocessor
    is fitted only on the inner fit partition, then used to transform both the
    early-stopping rows and the untouched outer validation rows.
    """
    _validate_task(task)
    if early_stopping_rounds < 1 or not 0.0 < validation_size < 1.0:
        raise ValueError("early_stopping_rounds and validation_size are invalid")
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have the same number of rows")

    indices = np.arange(len(X_train))
    stratify = np.asarray(y_train) if task == "classification" else None
    fit_indices, stop_indices = train_test_split(
        indices,
        test_size=validation_size,
        random_state=random_state,
        stratify=stratify,
    )
    X_fit, X_stop = X_train.iloc[fit_indices], X_train.iloc[stop_indices]
    y_fit, y_stop = y_train.iloc[fit_indices], y_train.iloc[stop_indices]

    preprocessor = make_preprocessor(X_fit)
    X_fit_ready = preprocessor.fit_transform(X_fit)
    X_stop_ready = preprocessor.transform(X_stop)
    clean_params = {
        key.removeprefix("model__"): value for key, value in best_params.items()
    }
    model = build_xgboost(
        task,
        random_state=random_state,
        early_stopping_rounds=early_stopping_rounds,
        model_params=clean_params,
    )
    model.fit(
        X_fit_ready,
        y_fit,
        eval_set=[(X_stop_ready, y_stop)],
        verbose=False,
    )
    return preprocessor, model, int(getattr(model, "best_iteration", model.n_estimators - 1))


def regression_metrics(y_true: Any, prediction: Any) -> dict[str, float]:
    """Return regression validation metrics for interest rate."""
    return {
        "R2": float(r2_score(y_true, prediction)),
        "MAE": float(mean_absolute_error(y_true, prediction)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, prediction))),
    }


def classification_metrics(
    y_true: Any,
    probability: Any,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Return probability and thresholded validation metrics for default risk."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    probability = np.asarray(probability, dtype=float).reshape(-1)
    if len(probability) != len(y_true):
        raise ValueError("probability and y_true lengths must match")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("probabilities must be finite and between 0 and 1")
    predicted = (probability >= threshold).astype(int)
    return {
        "ROC-AUC": float(roc_auc_score(y_true, probability)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "F1": float(f1_score(y_true, predicted, zero_division=0)),
    }


def load_boosting_data(
    root: str | Path = ".",
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Load project data through the shared raw-ID-aware preprocessing pipeline."""
    train, _ = load_project_data(root)
    predictors = prepare_predictors(train)
    return (
        predictors,
        train["interest_rate"].astype(float),
        train["default_12m"].astype(int),
        train,
    )


def make_holdout(
    X: pd.DataFrame,
    y: pd.Series,
    task: str,
    *,
    random_state: int = RANDOM_STATE,
):
    """Create a reproducible 80/20 holdout, stratified for classification."""
    _validate_task(task)
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y if task == "classification" else None,
    )

