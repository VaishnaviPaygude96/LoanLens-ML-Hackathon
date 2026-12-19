"""Step 4 tree and ensemble model factories for LoanLens."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sklearn.base import clone
from sklearn.ensemble import (
    BaggingClassifier,
    BaggingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


DEFAULT_RANDOM_STATE = 42
DEFAULT_DEPTH_GRID: tuple[int | None, ...] = (2, 4, 6, 8, None)


def build_tree_ensemble_models(
    task: str,
    preprocessor: Any,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_estimators: int = 200,
    cv_splits: int = 5,
    depth_grid: Sequence[int | None] = DEFAULT_DEPTH_GRID,
) -> dict[str, Any]:
    """Build leakage-aware tree models for regression or binary classification.

    The decision tree's ``max_depth`` is selected by cross-validation over the
    training partition. Bagging and random forest use bootstrap sampling and
    expose their native out-of-bag score for inspection.
    """
    if task not in {"regression", "classification"}:
        raise ValueError("task must be 'regression' or 'classification'")
    if n_estimators < 2:
        raise ValueError("n_estimators must be at least 2 for OOB scoring")
    if cv_splits < 2:
        raise ValueError("cv_splits must be at least 2")
    depths = list(depth_grid)
    if not depths or any(depth is not None and depth < 1 for depth in depths):
        raise ValueError("depth_grid must contain positive depths and/or None")

    def pipeline(estimator: Any) -> Pipeline:
        return Pipeline(
            steps=[("preprocessor", clone(preprocessor)), ("model", estimator)]
        )

    if task == "regression":
        tree = pipeline(DecisionTreeRegressor(random_state=random_state))
        tree_search = GridSearchCV(
            estimator=tree,
            param_grid={"model__max_depth": depths},
            scoring="neg_root_mean_squared_error",
            cv=KFold(n_splits=cv_splits, shuffle=True, random_state=random_state),
            n_jobs=1,
            refit=True,
        )
        bagging = BaggingRegressor(
            estimator=DecisionTreeRegressor(random_state=random_state),
            n_estimators=n_estimators,
            max_samples=0.8,
            bootstrap=True,
            oob_score=True,
            random_state=random_state,
            n_jobs=1,
        )
        forest = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=2,
            bootstrap=True,
            oob_score=True,
            random_state=random_state,
            n_jobs=1,
        )
        return {
            "Decision Tree (tuned)": tree_search,
            "Bagging": pipeline(bagging),
            "Random Forest": pipeline(forest),
        }

    tree = pipeline(
        DecisionTreeClassifier(class_weight="balanced", random_state=random_state)
    )
    tree_search = GridSearchCV(
        estimator=tree,
        param_grid={"model__max_depth": depths},
        scoring="roc_auc",
        cv=StratifiedKFold(
            n_splits=cv_splits, shuffle=True, random_state=random_state
        ),
        n_jobs=1,
        refit=True,
    )
    bagging = BaggingClassifier(
        estimator=DecisionTreeClassifier(
            class_weight="balanced", random_state=random_state
        ),
        n_estimators=n_estimators,
        max_samples=0.8,
        bootstrap=True,
        oob_score=True,
        random_state=random_state,
        n_jobs=1,
    )
    forest = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        bootstrap=True,
        oob_score=True,
        random_state=random_state,
        n_jobs=1,
    )
    return {
        "Decision Tree (tuned)": tree_search,
        "Bagging": pipeline(bagging),
        "Random Forest": pipeline(forest),
    }
