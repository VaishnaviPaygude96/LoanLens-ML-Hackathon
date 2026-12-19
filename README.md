# LoanLens — loan pricing and default risk

LoanLens estimates an applicant's loan interest rate and probability of default within 12 months. This repository contains the cleaned data, team modeling notebooks, a leakage-aware training and comparison pipeline, final submission generation, and a small Streamlit prediction app.

## Project contents

- `data/raw/`: source data and the original sample submission template.
- `data/processed/`: cleaned train and test data used by the modeling workflow.
- `notebooks/01_EDA_Data_Cleaning.ipynb`: team EDA and data quality review.
- `notebooks/02_Feature_Engineering_Preprocessing.ipynb`: engineered features and train-only preprocessing.
- `notebooks/03_Regression_Komal.ipynb` and `notebooks/04_Regression_Pratik (1).ipynb`: original team regression notebooks (preserved).
- `notebooks/04_Classification_Prathamesh.ipynb`: original team classification notebook (preserved).
- `notebooks/05_Classification_Vaishnavi.ipynb`: original team ensemble notebook (preserved).
- `notebooks/improved/05_Classification_Vaishnavi.ipynb`: updated classification workflow with aligned preprocessing and class weighting.
- `notebooks/06_ANN_Regression_Komal.ipynb`: original team ANN regression notebook (preserved).
- `notebooks/06_ANN_Regression.ipynb` and `notebooks/improved/07_ANN_Classification_Vaishnavi.ipynb`: updated MLP workflows for both targets.
- `notebooks/07_ANN_Classification_Vaishnavi.ipynb`: original team ANN classification notebook (preserved).
- `notebooks/08_Model_Benchmark_and_Selection.ipynb`: cross-validated comparison, threshold analysis, and residual review.
- `notebooks/09_Final_Integration_and_Submission.ipynb`: end-to-end final model and CSV generation.
- `notebooks/10_Tree_Ensemble_Models.ipynb`: Step 4 decision-tree depth tuning, bagging and random forests for both targets, validation metrics, OOB diagnostics, feature importance, and tree plots.
- `loanlens_tree_models.py` and `tests/test_tree_ensemble_models.py`: reusable estimator configurations and lightweight configuration/prediction-shape checks for Step 4.
- `notebooks/11_Boosting_AdaBoost_XGBoost.ipynb`: Step 5 AdaBoost and XGBoost randomized CV searches, leakage-safe validation, XGBoost early stopping, and metrics for both targets.
- `loanlens_boosting.py` and `tests/test_boosting.py`: reusable boosting search, early-stopping, metric, and lightweight prediction-shape helpers.
- `loanlens_pipeline.py`: shared feature engineering, preprocessing, model evaluation, model export, and final CSV builder.
- `app.py`: Streamlit interface that loads the saved model artifacts.
- `MODEL_CARD.md` and `PROJECT_AUDIT.md`: model documentation and current completion record.

## Set up

Use Python 3.10 or newer. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The project uses the cleaned data in `data/processed/` and restores an `is_new_to_credit` flag from raw credit-score missingness by matching IDs. IDs are then excluded from model predictors. The model features are detected from the data types; both targets are excluded from the predictors. The pipeline adds loan-to-income, principal-payment-to-monthly-income, and tenure-in-years features. Imputation, one-hot encoding, and scaling are fitted within each model pipeline using training folds only.

## Train, compare, and create the submission

```powershell
python loanlens_pipeline.py
```

This compares linear and log-target regression, regularized regression, decision trees, bagging, random forests, AdaBoost, gradient boosting, XGBoost when installed, and MLP neural networks. It evaluates both targets with five-fold cross-validation and a stratified holdout for classification. The selected regression model minimizes cross-validation RMSE; the selected classification model maximizes cross-validation ROC-AUC.

The workflow writes new outputs without replacing the sample submission:

- `models/regression/best_regression.joblib`
- `models/classification/best_classification.joblib`
- `reports/regression_model_comparison.csv`
- `reports/classification_model_comparison.csv`
- `reports/final_model_metrics.json`
- `data/predictions/regression/loanlens_regression_predictions.csv`
- `data/predictions/classification/loanlens_classification_predictions.csv`
- `submissions/loanlens_final_submission.csv`

The classification submission column contains probabilities, not thresholded class labels. The F1-optimized threshold is reported in the metrics and is for validation analysis.

## Run the prediction app

After training has produced both model files:

```powershell
streamlit run app.py
```

The app estimates interest rate and default probability for one borrower and includes a no-credit-history input. It is a demonstration of the fitted models, not a credit approval tool.

## Notebooks

Run notebooks from the repository root so the relative data paths resolve. Original team notebooks are preserved unchanged. The Pratik regression notebook expects `train_clean.csv` and `test_clean.csv`; the Colab runner creates these aliases in a temporary working directory. Updated Vaishnavi classification notebooks are saved separately under `notebooks/improved/`.

## Evaluation and limitations

Metrics are generated from the current data when the pipeline is run; no unrun performance numbers are claimed here. The training sample contains 4,000 rows and the positive default class is about 9.75%, so validation estimates may vary and probability calibration should be checked before operational use. Read [MODEL_CARD.md](MODEL_CARD.md) and [PROJECT_AUDIT.md](PROJECT_AUDIT.md) for scope, risks, and remaining external submission steps.

