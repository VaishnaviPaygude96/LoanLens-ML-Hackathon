"""Reproducible LoanLens model comparison, model saving, and submission build."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "data" / "processed" / "loanlens_train_clean.csv"
TEST_PATH = ROOT / "data" / "processed" / "loanlens_test_clean.csv"
SAMPLE_SUBMISSION_PATH = ROOT / "data" / "raw" / "loanlens_sample_submission.csv"
TARGETS = ("interest_rate", "default_12m")
RANDOM_STATE = 42


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add documented, target-independent ratios while retaining raw columns."""
    features = frame.copy()

    if {"loan_amount_lakh", "income_lakh"}.issubset(features.columns):
        income = pd.to_numeric(features["income_lakh"], errors="coerce").replace(0, np.nan)
        loan = pd.to_numeric(features["loan_amount_lakh"], errors="coerce")
        features["loan_to_income"] = loan / income

    if {"loan_amount_lakh", "tenure_months", "income_lakh"}.issubset(features.columns):
        tenure = pd.to_numeric(features["tenure_months"], errors="coerce").replace(0, np.nan)
        income = pd.to_numeric(features["income_lakh"], errors="coerce").replace(0, np.nan)
        # Principal-only monthly payment proxy; it does not include loan interest.
        features["principal_payment_to_monthly_income"] = (
            pd.to_numeric(features["loan_amount_lakh"], errors="coerce") / tenure
        ) / (income / 12.0)

    if "tenure_months" in features.columns:
        features["tenure_years"] = pd.to_numeric(features["tenure_months"], errors="coerce") / 12.0

    return features.replace([np.inf, -np.inf], np.nan)


def prepare_predictors(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove identifiers and both targets, then create shared borrower features."""
    predictors = frame.drop(columns=["id", *TARGETS], errors="ignore")
    return engineer_features(predictors)


def load_project_data(root: Path | str = ROOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cleaned splits and restore raw missing-credit-score information by ID."""
    root = Path(root).resolve()
    train = pd.read_csv(root / "data" / "processed" / "loanlens_train_clean.csv")
    test = pd.read_csv(root / "data" / "processed" / "loanlens_test_clean.csv")
    for split, frame in (("train", train), ("test", test)):
        raw_path = root / "data" / "raw" / f"loanlens_{split}.csv"
        raw_credit = pd.read_csv(raw_path, usecols=["id", "credit_score"])
        if raw_credit["id"].isna().any() or raw_credit["id"].duplicated().any():
            raise ValueError(f"Raw {split} IDs must be present and unique")
        if set(raw_credit["id"]) != set(frame["id"]):
            raise ValueError(f"Raw and processed {split} IDs do not match")
        missing_credit_score = raw_credit.set_index("id")["credit_score"].isna()
        frame["is_new_to_credit"] = frame["id"].map(missing_credit_score).astype("int8")
    return train, test


def make_preprocessor(predictors: pd.DataFrame) -> ColumnTransformer:
    """Build train-fitted imputing, encoding, and scaling for detected columns."""
    numeric_columns = predictors.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = predictors.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def _candidate_specs(task: str, y_train: pd.Series) -> list[tuple[str, Any, bool]]:
    """Return (name, estimator, log_target) candidates for a task."""
    if task == "regression":
        specs: list[tuple[str, Any, bool]] = [
            ("Linear Regression", LinearRegression(), False),
            ("Linear Regression (log target)", LinearRegression(), True),
            ("Ridge", Ridge(alpha=1.0), False),
            ("Ridge (log target)", Ridge(alpha=1.0), True),
            ("Lasso", Lasso(alpha=0.01, max_iter=20000), False),
            ("Lasso (log target)", Lasso(alpha=0.01, max_iter=20000), True),
            ("ElasticNet", ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000), False),
            ("ElasticNet (log target)", ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000), True),
            ("Decision Tree", DecisionTreeRegressor(min_samples_leaf=5, random_state=RANDOM_STATE), False),
            ("Bagging", BaggingRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1), False),
            ("Random Forest", RandomForestRegressor(
                n_estimators=200, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1
            ), False),
            ("AdaBoost", AdaBoostRegressor(n_estimators=150, random_state=RANDOM_STATE), False),
            ("Gradient Boosting", GradientBoostingRegressor(
                n_estimators=150, learning_rate=0.05, max_depth=2, random_state=RANDOM_STATE
            ), False),
            ("ANN (MLP Regressor)", MLPRegressor(
                hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
                max_iter=400, random_state=RANDOM_STATE,
            ), False),
        ]
        try:
            from xgboost import XGBRegressor

            specs.insert(
                -1,
                ("XGBoost", XGBRegressor(
                    n_estimators=200, learning_rate=0.04, max_depth=3,
                    subsample=0.8, colsample_bytree=0.8, objective="reg:squarederror",
                    random_state=RANDOM_STATE, n_jobs=1,
                ), False),
            )
        except ImportError:
            warnings.warn("xgboost is not installed; XGBoost regression is skipped.", stacklevel=2)
        return specs

    if task == "classification":
        class_counts = pd.Series(y_train).value_counts()
        negative_count = int(class_counts.get(0, 0))
        positive_count = int(class_counts.get(1, 0))
        scale_pos_weight = negative_count / max(positive_count, 1)
        specs = [
            ("Logistic Regression", LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
            ), False),
            ("Decision Tree", DecisionTreeClassifier(
                max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=RANDOM_STATE
            ), False),
            ("Bagging", BaggingClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1), False),
            ("Random Forest", RandomForestClassifier(
                n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
                random_state=RANDOM_STATE, n_jobs=1,
            ), False),
            ("AdaBoost", AdaBoostClassifier(n_estimators=150, learning_rate=0.5, random_state=RANDOM_STATE), False),
            ("Gradient Boosting", GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.05, max_depth=2, random_state=RANDOM_STATE
            ), False),
            ("ANN (MLP Classifier)", MLPClassifier(
                hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
                max_iter=400, random_state=RANDOM_STATE,
            ), False),
        ]
        try:
            from xgboost import XGBClassifier

            specs.insert(
                -1,
                ("XGBoost", XGBClassifier(
                    n_estimators=200, learning_rate=0.04, max_depth=3,
                    min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                    random_state=RANDOM_STATE, n_jobs=1,
                ), False),
            )
        except ImportError:
            warnings.warn("xgboost is not installed; XGBoost classification is skipped.", stacklevel=2)
        return specs

    raise ValueError("task must be 'regression' or 'classification'")


def _make_pipeline(predictors: pd.DataFrame, estimator: Any, log_target: bool) -> Any:
    model_pipeline = Pipeline(
        steps=[("preprocessor", make_preprocessor(predictors)), ("model", clone(estimator))]
    )
    if log_target:
        return TransformedTargetRegressor(
            regressor=model_pipeline, func=np.log1p, inverse_func=np.expm1
        )
    return model_pipeline


def _positive_probability(model: Any, predictors: pd.DataFrame) -> np.ndarray:
    classes = np.asarray(model.classes_)
    positive_column = int(np.flatnonzero(classes == 1)[0])
    return model.predict_proba(predictors)[:, positive_column]


def benchmark_models(
    predictors: pd.DataFrame,
    target: pd.Series,
    task: str,
    validation_size: float = 0.2,
    cv_splits: int = 5,
) -> dict[str, Any]:
    """Cross-validate candidates and score them on one held-out validation split."""
    if not target.index.equals(predictors.index):
        raise ValueError("Predictor and target rows must have matching indices")
    if target.isna().any():
        raise ValueError("Target values cannot be missing")
    if task == "regression":
        target = pd.to_numeric(target, errors="raise").astype(float)
        if not np.isfinite(target.to_numpy(dtype=float)).all():
            raise ValueError("Regression target values must be finite")
        if (target <= -1).any():
            raise ValueError("Interest-rate values must be greater than -1 for log-target comparison")
    elif task == "classification":
        target = pd.to_numeric(target, errors="raise")
        if set(pd.unique(target)) != {0, 1}:
            raise ValueError("default_12m must contain both binary labels 0 and 1")
    else:
        raise ValueError("task must be 'regression' or 'classification'")

    stratify = target if task == "classification" else None
    x_train, x_val, y_train, y_val = train_test_split(
        predictors,
        target,
        test_size=validation_size,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )
    if task == "classification":
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
        selection_column = "CV ROC-AUC mean"
    elif task == "regression":
        cv = KFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
        selection_column = "CV RMSE mean"
    else:
        raise ValueError("task must be 'regression' or 'classification'")

    results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Any] = {}
    for name, estimator, log_target in _candidate_specs(task, y_train):
        model = _make_pipeline(x_train, estimator, log_target)
        if task == "classification":
            if name == "XGBoost":
                # Derive imbalance weights from each inner training fold only.
                fold_scores = []
                for fold_train, fold_val in cv.split(x_train, y_train):
                    fold_y = y_train.iloc[fold_train]
                    fold_negative = int((fold_y == 0).sum())
                    fold_positive = int((fold_y == 1).sum())
                    fold_estimator = clone(estimator).set_params(
                        scale_pos_weight=fold_negative / max(fold_positive, 1)
                    )
                    fold_model = _make_pipeline(
                        x_train.iloc[fold_train], fold_estimator, log_target=False
                    )
                    fold_model.fit(x_train.iloc[fold_train], fold_y)
                    fold_probabilities = _positive_probability(
                        fold_model, x_train.iloc[fold_val]
                    )
                    fold_scores.append(
                        roc_auc_score(y_train.iloc[fold_val], fold_probabilities)
                    )
                scores = np.asarray(fold_scores)
            else:
                scores = cross_validate(
                    model, x_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1,
                    return_train_score=False, error_score="raise",
                )["test_score"]
            model.fit(x_train, y_train)
            probabilities = _positive_probability(model, x_val)
            predictions = (probabilities >= 0.5).astype(int)
            results.append({
                "Model": name,
                "CV ROC-AUC mean": float(np.mean(scores)),
                "CV ROC-AUC std": float(np.std(scores, ddof=1)),
                "Validation Accuracy": float(accuracy_score(y_val, predictions)),
                "Validation Precision": float(precision_score(y_val, predictions, zero_division=0)),
                "Validation Recall": float(recall_score(y_val, predictions, zero_division=0)),
                "Validation F1": float(f1_score(y_val, predictions, zero_division=0)),
                "Validation ROC-AUC": float(roc_auc_score(y_val, probabilities)),
            })
        else:
            scores = cross_validate(
                model,
                x_train,
                y_train,
                cv=cv,
                scoring={
                    "mse": "neg_mean_squared_error",
                    "mae": "neg_mean_absolute_error",
                    "r2": "r2",
                },
                n_jobs=1,
                return_train_score=False,
                error_score="raise",
            )
            fold_rmse = np.sqrt(-scores["test_mse"])
            model.fit(x_train, y_train)
            predictions = model.predict(x_val)
            results.append({
                "Model": name,
                "CV RMSE mean": float(np.mean(fold_rmse)),
                "CV RMSE std": float(np.std(fold_rmse, ddof=1)),
                "CV MAE mean": float(np.mean(-scores["test_mae"])),
                "CV MAE std": float(np.std(-scores["test_mae"], ddof=1)),
                "CV R2 mean": float(np.mean(scores["test_r2"])),
                "CV R2 std": float(np.std(scores["test_r2"], ddof=1)),
                "Validation RMSE": float(np.sqrt(mean_squared_error(y_val, predictions))),
                "Validation MAE": float(mean_absolute_error(y_val, predictions)),
                "Validation R2": float(r2_score(y_val, predictions)),
            })
        fitted_pipelines[name] = model

    comparison = pd.DataFrame(results)
    ascending = task == "regression"
    comparison = comparison.sort_values(selection_column, ascending=ascending).reset_index(drop=True)
    best_name = str(comparison.loc[0, "Model"])
    best_model = fitted_pipelines[best_name]
    best_predictions = best_model.predict(x_val)

    diagnostics: dict[str, Any] = {
        "y_validation": y_val.copy(),
        "predictions": np.asarray(best_predictions),
        "best_model_name": best_name,
        "selection_metric": selection_column,
    }
    if task == "classification":
        probabilities = _positive_probability(best_model, x_val)
        precision, recall, thresholds = precision_recall_curve(y_val, probabilities)
        f1_values = (2 * precision[:-1] * recall[:-1]) / np.maximum(
            precision[:-1] + recall[:-1], np.finfo(float).eps
        )
        best_threshold = float(thresholds[int(np.argmax(f1_values))]) if len(thresholds) else 0.5
        diagnostics.update({
            "probabilities": probabilities,
            "default_threshold": 0.5,
            "f1_threshold": best_threshold,
            "confusion_matrix_default": confusion_matrix(y_val, probabilities >= 0.5).tolist(),
            "confusion_matrix_f1_threshold": confusion_matrix(y_val, probabilities >= best_threshold).tolist(),
            "classification_report_default": classification_report(
                y_val, probabilities >= 0.5, output_dict=True, zero_division=0
            ),
        })
    else:
        diagnostics["residuals"] = np.asarray(y_val) - np.asarray(best_predictions)

    return {
        "comparison": comparison,
        "best_model_name": best_name,
        "best_model": best_model,
        "pipelines": fitted_pipelines,
        "diagnostics": diagnostics,
        "validation_rows": int(len(y_val)),
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def run_project(root: Path | str = ROOT) -> dict[str, Any]:
    """Evaluate both targets, save fitted pipelines, and create a final CSV."""
    root = Path(root).resolve()
    sample_path = root / "data" / "raw" / "loanlens_sample_submission.csv"
    train, test = load_project_data(root)
    required_train = {"id", "interest_rate", "default_12m"}
    if missing := required_train.difference(train.columns):
        raise ValueError(f"Training data is missing required columns: {sorted(missing)}")
    if "id" not in test.columns:
        raise ValueError("Test data is missing required column: id")
    if train["id"].isna().any() or test["id"].isna().any():
        raise ValueError("Train and test IDs must be present")
    if train["id"].duplicated().any() or test["id"].duplicated().any():
        raise ValueError("Train and test IDs must be unique")

    predictors = prepare_predictors(train)
    test_predictors = prepare_predictors(test)
    missing_features = set(predictors.columns).difference(test_predictors.columns)
    extra_features = set(test_predictors.columns).difference(predictors.columns)
    if missing_features or extra_features:
        raise ValueError(
            "Train/test feature schema mismatch; "
            f"missing from test={sorted(missing_features)}, extra in test={sorted(extra_features)}"
        )
    test_predictors = test_predictors.loc[:, predictors.columns]

    sample_ids = None
    if sample_path.exists():
        sample_ids = pd.read_csv(sample_path, usecols=["id"])
        if sample_ids["id"].isna().any() or sample_ids["id"].duplicated().any():
            raise ValueError("Sample-submission IDs must be present and unique")
        if set(sample_ids["id"]) != set(test["id"]):
            raise ValueError("Sample-submission IDs do not match processed test IDs")

    model_dir = root / "models"
    report_dir = root / "reports"
    regression_dir = root / "data" / "predictions" / "regression"
    classification_dir = root / "data" / "predictions" / "classification"
    submission_dir = root / "submissions"
    for directory in (model_dir / "regression", model_dir / "classification", report_dir,
                      regression_dir, classification_dir, submission_dir):
        directory.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, Any] = {}
    predictions_by_task: dict[str, pd.DataFrame] = {}
    for task, target_name in (("regression", "interest_rate"), ("classification", "default_12m")):
        benchmark = benchmark_models(predictors, train[target_name], task)
        comparison = benchmark["comparison"]
        comparison.to_csv(report_dir / f"{task}_model_comparison.csv", index=False)

        final_model = clone(benchmark["best_model"])
        if task == "classification" and benchmark["best_model_name"] == "XGBoost":
            negative_count = int((train[target_name] == 0).sum())
            positive_count = int((train[target_name] == 1).sum())
            final_model.set_params(
                model__scale_pos_weight=negative_count / max(positive_count, 1)
            )
        final_model.fit(predictors, train[target_name])
        if task == "regression":
            values = final_model.predict(test_predictors)
            if not np.isfinite(values).all():
                raise ValueError("Regression model returned non-finite interest-rate predictions")
            output = pd.DataFrame({"id": test["id"], target_name: values})
            output.to_csv(regression_dir / "loanlens_regression_predictions.csv", index=False)
            artifact_path = model_dir / "regression" / "best_regression.joblib"
            selection_metric = "lowest five-fold cross-validation RMSE"
            threshold = None
        else:
            values = _positive_probability(final_model, test_predictors)
            if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                raise ValueError("Classifier output must be finite probabilities in [0, 1]")
            output = pd.DataFrame({"id": test["id"], target_name: values})
            output.to_csv(classification_dir / "loanlens_classification_predictions.csv", index=False)
            artifact_path = model_dir / "classification" / "best_classification.joblib"
            selection_metric = "highest five-fold cross-validation ROC-AUC"
            threshold = benchmark["diagnostics"]["f1_threshold"]

        artifact = {
            "pipeline": final_model,
            "task": task,
            "target": target_name,
            "model_name": benchmark["best_model_name"],
            "selection_metric": selection_metric,
            "validation_diagnostics": benchmark["diagnostics"],
            "classification_threshold_f1": threshold,
            "feature_columns": predictors.columns.tolist(),
        }
        joblib.dump(artifact, artifact_path)
        predictions_by_task[task] = output
        summaries[task] = {
            "target": target_name,
            "selected_model": benchmark["best_model_name"],
            "selection_metric": selection_metric,
            "validation_rows": benchmark["validation_rows"],
            "best_row": comparison.iloc[0].to_dict(),
            "classification_f1_threshold": threshold,
            "model_artifact": str(artifact_path.relative_to(root)),
        }

    if sample_ids is not None:
        ids = sample_ids["id"].to_frame()
    else:
        ids = test[["id"]].copy()

    final_submission = ids.merge(predictions_by_task["regression"], on="id", how="left", validate="one_to_one")
    final_submission = final_submission.merge(
        predictions_by_task["classification"], on="id", how="left", validate="one_to_one"
    )
    if final_submission[["interest_rate", "default_12m"]].isna().any().any():
        raise ValueError("The sample submission IDs do not match the processed test IDs")
    final_submission = final_submission[["id", "interest_rate", "default_12m"]]
    submission_path = submission_dir / "loanlens_final_submission.csv"
    final_submission.to_csv(submission_path, index=False)

    summary_path = report_dir / "final_model_metrics.json"
    summary_path.write_text(json.dumps(summaries, indent=2, default=_json_default), encoding="utf-8")
    print(f"Final submission written to: {submission_path}")
    print(f"Model metrics written to: {summary_path}")
    return {"models": summaries, "submission_path": submission_path, "submission": final_submission}


if __name__ == "__main__":
    run_project()

