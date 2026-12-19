"""Lightweight configuration and output-shape tests for Step 5 boosting models."""
import unittest
import numpy as np
import pandas as pd

from loanlens_boosting import (
    build_adaboost, boosting_search_space, classification_metrics,
    regression_metrics,
)


class BoostingTests(unittest.TestCase):
    def test_adaboost_estimators_construct_for_both_tasks(self):
        for task in ("regression", "classification"):
            model = build_adaboost(task)
            self.assertGreaterEqual(model.n_estimators, 1)
            self.assertEqual(model.random_state, 42)

    def test_search_spaces_cover_expected_parameters(self):
        self.assertIn("model__learning_rate", boosting_search_space("regression", "AdaBoost"))
        self.assertIn("model__max_depth", boosting_search_space("classification", "XGBoost"))

    def test_metric_helpers_return_finite_values(self):
        reg = regression_metrics([1.0, 2.0, 3.0], [1.1, 1.9, 3.1])
        self.assertEqual(set(reg), {"MAE", "RMSE", "R2"})
        cls = classification_metrics([0, 0, 1, 1], [0.1, 0.3, 0.7, 0.9])
        self.assertAlmostEqual(cls["ROC_AUC"], 1.0)
        self.assertEqual(cls["threshold"], 0.5)

    def test_adaboost_prediction_shapes(self):
        X = pd.DataFrame({"amount": np.arange(40, dtype=float), "purpose": ["A", "B"] * 20})
        y_reg = np.linspace(1.0, 10.0, 40)
        y_cls = np.array([0, 1] * 20)
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        from sklearn.ensemble import AdaBoostRegressor, AdaBoostClassifier
        from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
        numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))])
        pre = ColumnTransformer([("num", numeric, ["amount"]), ("cat", categorical, ["purpose"])])
        X_test = X.iloc[-5:]
        for estimator, target, classification in (
            (AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=2), n_estimators=5, random_state=42), y_reg, False),
            (AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2), n_estimators=5, random_state=42), y_cls, True),
        ):
            pipe = Pipeline([("pre", pre), ("model", estimator)])
            pipe.fit(X.iloc[:-5], target[:-5])
            self.assertEqual(pipe.predict(X_test).shape, (5,))
            if classification:
                self.assertEqual(pipe.predict_proba(X_test).shape, (5, 2))


if __name__ == "__main__":
    unittest.main()
