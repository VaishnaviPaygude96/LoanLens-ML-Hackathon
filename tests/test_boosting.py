"""Lightweight configuration and prediction-shape checks for Step 5."""

import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.model_selection import RandomizedSearchCV

from loanlens_boosting import (
    build_adaboost,
    build_boosting_pipeline,
    build_xgboost,
    boosting_search_space,
    classification_metrics,
    make_search,
    regression_metrics,
)


class BoostingTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame(
            {
                "amount": np.arange(48, dtype=float),
                "purpose": ["A", "B", "C"] * 16,
            }
        )

    def test_model_construction_for_both_tasks(self):
        self.assertIsInstance(build_adaboost("regression"), AdaBoostRegressor)
        self.assertIsInstance(build_adaboost("classification"), AdaBoostClassifier)
        self.assertEqual(build_adaboost("regression").random_state, 42)
        for task, expected_type in (
            ("regression", "XGBRegressor"),
            ("classification", "XGBClassifier"),
        ):
            model = build_xgboost(task, early_stopping_rounds=5)
            self.assertEqual(type(model).__name__, expected_type)
            self.assertEqual(model.get_params()["early_stopping_rounds"], 5)
            self.assertEqual(model.get_params()["random_state"], 42)

    def test_search_spaces_and_cv_search_construction(self):
        self.assertIn("model__estimator__max_depth", boosting_search_space("regression", "AdaBoost"))
        self.assertIn("model__max_depth", boosting_search_space("classification", "XGBoost"))
        self.assertIn("model__scale_pos_weight", boosting_search_space("classification", "XGBoost"))
        y = pd.Series([0, 1] * 24)
        for name in ("AdaBoost", "XGBoost"):
            search = make_search(
                "classification", name, self.X, y, n_iter=1, cv_splits=2
            )
            self.assertIsInstance(search, RandomizedSearchCV)
            self.assertEqual(search.cv.n_splits, 2)
            self.assertEqual(search.random_state, 42)

    def test_prediction_shapes_for_both_models_and_targets(self):
        X_train, X_valid = self.X.iloc[:40], self.X.iloc[40:]
        targets = {
            "regression": pd.Series(np.linspace(1.0, 10.0, 40)),
            "classification": pd.Series([0, 1] * 20),
        }
        for task, y_train in targets.items():
            for name in ("AdaBoost", "XGBoost"):
                with self.subTest(task=task, model=name):
                    pipeline = build_boosting_pipeline(task, name, X_train)
                    pipeline.set_params(model__n_estimators=8)
                    pipeline.fit(X_train, y_train)
                    self.assertEqual(pipeline.predict(X_valid).shape, (len(X_valid),))
                    if task == "classification":
                        probability = pipeline.predict_proba(X_valid)
                        self.assertEqual(probability.shape, (len(X_valid), 2))
                        self.assertTrue(np.all((probability >= 0) & (probability <= 1)))

    def test_metric_helpers(self):
        regression = regression_metrics([1.0, 2.0, 3.0], [1.1, 1.9, 3.1])
        self.assertEqual(set(regression), {"R2", "MAE", "RMSE"})
        classification = classification_metrics([0, 0, 1, 1], [0.1, 0.3, 0.7, 0.9])
        self.assertAlmostEqual(classification["ROC-AUC"], 1.0)


if __name__ == "__main__":
    unittest.main()

