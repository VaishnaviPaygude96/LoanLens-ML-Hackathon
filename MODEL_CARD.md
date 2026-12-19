# LoanLens model card

## Summary

LoanLens is a project model that estimates (1) a loan interest rate and (2) the probability of default within 12 months. `loanlens_pipeline.py` compares candidate models and saves the selected regression and classification pipelines for the Streamlit demonstration app.

## Intended use

- Educational and hackathon evaluation using the supplied LoanLens dataset.
- Producing a probability and an interest-rate estimate for review in a demo app.

The model is not approved for lending, credit eligibility, pricing, collections, or any other real customer decision. A human must not interpret the demo output as a recommendation.

## Data

- Training input: `data/processed/loanlens_train_clean.csv` (4,000 rows in the current copy).
- Test input: `data/processed/loanlens_test_clean.csv`.
- Regression target: `interest_rate`.
- Classification target: `default_12m` (0/1; 9.75% positive in the current training file).
- Identifier: `id`; excluded from model features.
- Both target columns are excluded from both sets of model predictors to prevent cross-target leakage.

The feature pipeline detects numeric and categorical columns from the training frame. It restores `is_new_to_credit` from missing `credit_score` values in the raw files by matching IDs to the cleaned data, then excludes IDs from the model. It adds loan-to-income, principal-payment-to-monthly-income, and tenure-in-years features. The principal-payment feature is a simple principal-only proxy and does not calculate an interest-inclusive EMI.

## Training and model selection

Each candidate is wrapped in a scikit-learn pipeline. Numerical values are median-imputed and scaled; categories are most-frequent-imputed and one-hot encoded with unknown-category handling. The preprocessor is fitted inside each cross-validation fold. Classification uses a stratified holdout and stratified five-fold cross-validation. Regression uses a five-fold shuffled split and compares both raw and `log1p` target variants for the linear family.

Candidate families include linear and regularized regression, decision trees, bagging, random forests, AdaBoost, gradient boosting, XGBoost when installed, and MLP neural networks with early stopping. Regression selection uses the lowest mean cross-validation RMSE. Classification selection uses the highest mean cross-validation ROC-AUC. The validation report includes RMSE, MAE, and R² for regression, and accuracy, precision, recall, F1, ROC-AUC, confusion matrices, and an F1-based threshold analysis for classification.

The final submission reports the continuous regression prediction and the positive-class probability. It preserves the ID order from `data/raw/loanlens_sample_submission.csv` and writes to `submissions/loanlens_final_submission.csv`; it never replaces the original template.

## Performance

No metrics are published in this card before the current pipeline has been run. `python loanlens_pipeline.py` writes the selected models and current comparison results to `reports/`. Record the resulting validation and cross-validation metrics here after reviewing them; do not substitute the older notebook's hard-coded comparison figures.

## Known limitations and risks

- The training set is small and the default class is imbalanced; model rankings and threshold metrics can vary across splits.
- Accuracy alone is not a useful measure of default detection on this class distribution.
- Cross-validation and holdout metrics are estimates on the supplied dataset, not evidence of performance in a different population or time period.
- Probabilities have not been calibrated for deployment; decision thresholds depend on costs and policy choices not represented here.
- The loan-to-income features use the supplied units and assume `income_lakh` is annual. The principal-payment proxy ignores interest and fees.
- Sensitive demographic and financial features may create disparate impact. No fairness evaluation or approval-use validation is included.
- The app is a demo. It has no authentication, monitoring, audit logging, drift checks, or safeguards for production deployment.

## Maintenance

Regenerate model comparison reports and model artifacts after any data, feature, or training change. Review feature definitions, subgroup performance, probability calibration, and applicable policies before any use beyond the educational project.

