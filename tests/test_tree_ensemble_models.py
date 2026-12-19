"""Small configuration and output-shape checks for the Step 4 estimators."""

import unittest

import numpy as np
import pandas as pd

from loanlens_pipeline import make_preprocessor
from loanlens_tree_models import build_tree_ensemble_models


class TreeEnsembleModelTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame(
            {
                "income": np.arange(48, dtype=float) + 1,
                "loan_grade": ["A", "B", "C"] * 16,
            }
        )
        self.preprocessor = make_preprocessor(self.X)

    def test_model_configuration_enables_bootstrap_oob(self):
        for task in ("regression", "classification"):
            with self.subTest(task=task):
                models = build_tree_ensemble_models(
                    task,
                    self.preprocessor,
                    n_estimators=20,
                    cv_splits=2,
                    depth_grid=(2, None),
                )
                self.assertEqual(
                    models["Decision Tree (tuned)"].param_grid["model__max_depth"],
                    [2, None],
                )
                for name in ("Bagging", "Random Forest"):
                    model = models[name].named_steps["model"]
                    self.assertTrue(model.bootstrap)
                    self.assertTrue(model.oob_score)
                    self.assertEqual(model.random_state, 42)

    def test_prediction_shapes_for_both_targets(self):
        X_train, X_valid = self.X.iloc[:40], self.X.iloc[40:]
        targets = {
            "regression": pd.Series(np.linspace(5.0, 18.0, 40)),
            "classification": pd.Series([0, 1] * 20),
        }
        for task, y_train in targets.items():
            with self.subTest(task=task):
                models = build_tree_ensemble_models(
                    task,
                    make_preprocessor(X_train),
                    n_estimators=20,
                    cv_splits=2,
                    depth_grid=(2, None),
                )
                for estimator in models.values():
                    estimator.fit(X_train, y_train)
                    prediction = estimator.predict(X_valid)
                    self.assertEqual(prediction.shape, (len(X_valid),))
                    if task == "classification":
                        probabilities = estimator.predict_proba(X_valid)
                        self.assertEqual(probabilities.shape, (len(X_valid), 2))
                        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))


if __name__ == "__main__":
    unittest.main()
