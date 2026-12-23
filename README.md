
# LoanLens — Retail Lending Interest Rate and Default Risk Prediction

LoanLens is a machine-learning project developed for the Saarthi360 ML Hackathon at C-DAC Mumbai. It predicts two important lending outcomes using applicant and loan information:

1. **Interest Rate Prediction** — Regression
2. **12-Month Loan Default Prediction** — Binary Classification

The project combines data analysis, feature engineering, machine learning, ensemble learning, neural networks, model evaluation and an interactive prediction application.

> **Note:** LoanLens is an educational and hackathon prototype. Its predictions are decision-support estimates, not automatic loan approval or rejection decisions.

## Problem Statement

Financial institutions need reliable ways to estimate loan interest rates and identify borrowers who may default. Traditional manual assessment can be time-consuming and may not consistently capture relationships between applicant characteristics, credit history and loan attributes.

LoanLens aims to build a machine-learning-based solution that estimates loan interest rates and predicts the probability of default within 12 months.

## Project Objectives

- Analyse applicant and loan-related data.
- Perform data cleaning and exploratory data analysis.
- Engineer meaningful financial and credit-related features.
- Build leakage-safe preprocessing pipelines.
- Implement regression and classification algorithms.
- Compare models using appropriate evaluation metrics.
- Tune model hyperparameters using cross-validation.
- Generate predictions for unseen test data.
- Develop an interactive prediction application.

## Dataset Overview

| Dataset | Records |
|---|---:|
| Training dataset | 4,000 |
| Testing dataset | 1,500 |

**Prediction targets:**

- `interest_rate` — Continuous numerical target.
- `default_12m` — Binary target indicating 12-month default.

**Major feature categories:**

- Applicant demographics
- Employment and income
- Credit score and credit history
- Existing financial obligations
- Loan amount and tenure
- City tier and banking relationship

The default class is approximately 9.75% of the training dataset, making class imbalance an important consideration.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Streamlit
- Jupyter Notebook / Google Colab
- Git and GitHub

## Machine Learning Algorithms

### Regression — Interest Rate Prediction

- Linear Regression
- Polynomial Regression
- Ridge Regression
- Lasso Regression
- Elastic Net
- Decision Tree Regressor
- Random Forest Regressor
- Bagging Regressor
- AdaBoost Regressor
- Gradient Boosting Regressor
- XGBoost Regressor
- Artificial Neural Network

### Classification — Default Risk Prediction

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Bagging Classifier
- AdaBoost Classifier
- Gradient Boosting Classifier
- XGBoost Classifier
- Artificial Neural Network

## Project Workflow

1. Data collection and understanding
2. Exploratory Data Analysis
3. Data cleaning and preprocessing
4. Feature engineering
5. Regression model development
6. Classification model development
7. Decision tree and ensemble modelling
8. AdaBoost and XGBoost modelling
9. Neural network implementation
10. Hyperparameter tuning and cross-validation
11. Model evaluation and selection
12. Final prediction generation
13. Interactive application development

## Project Structure

```text
LoanLens-ML-Hackathon/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── predictions/
│
├── notebooks/
│   ├── 01_EDA_Data_Cleaning.ipynb
│   ├── 02_Feature_Engineering_Preprocessing.ipynb
│   ├── 03_Regression_Komal.ipynb
│   ├── 04_Regression_Pratik (1).ipynb
│   ├── 04_Classification_Prathamesh.ipynb
│   ├── 05_Classification_Vaishnavi.ipynb
│   ├── 06_ANN_Regression_Komal.ipynb
│   ├── 07_ANN_Classification_Vaishnavi.ipynb
│   ├── 08_Model_Benchmark_and_Selection.ipynb
│   ├── 09_Final_Integration_and_Submission.ipynb
│   ├── 10_Tree_Ensemble_Models.ipynb
│   └── 11_Boosting_AdaBoost_XGBoost.ipynb
│
├── models/
├── reports/
├── submissions/
│
├── tests/
│
├── loanlens_pipeline.py
├── loanlens_tree_models.py
├── loanlens_boosting.py
├── app.py
├── requirements.txt
├── MODEL_CARD.md
├── PROJECT_AUDIT.md
└── README.md
```

## Data Preprocessing

The project uses a structured preprocessing pipeline:

- Missing-value imputation
- Numerical feature scaling
- Categorical feature encoding
- Feature engineering
- Identifier and target exclusion
- Train-validation separation

Preprocessing is integrated into Scikit-learn pipelines to prevent information leakage during cross-validation.

## Model Evaluation

### Regression Metrics

- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

### Classification Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

ROC-AUC and probability-based evaluation are particularly important because the default dataset is imbalanced.

## Step 5: AdaBoost and XGBoost

The project includes a dedicated boosting notebook:

`notebooks/11_Boosting_AdaBoost_XGBoost.ipynb`

It covers:

- AdaBoost Regressor
- AdaBoost Classifier
- XGBoost Regressor
- XGBoost Classifier
- RandomizedSearchCV
- Five-fold cross-validation
- Hyperparameter tuning
- XGBoost early stopping
- Regression and classification evaluation
- Model comparison and visualization

The outer validation data is kept separate from hyperparameter tuning and XGBoost early stopping.


## Submission Format

The final prediction file uses the following columns:

```text
id,interest_rate,default_12m
```

The `default_12m` column contains predicted probabilities between 0 and 1 rather than hard class labels.

The original sample submission template is preserved separately.

## Responsible AI and Limitations

- The dataset is relatively small.
- Default prediction involves class imbalance.
- Model probabilities require calibration before operational use.
- Feature importance does not establish causality.
- Fairness and subgroup performance require additional evaluation.
- Predictions must not be treated as automatic credit approval decisions.

Refer to [MODEL_CARD.md](MODEL_CARD.md) for further details.

## Team

Developed collaboratively as part of the **C-DAC Mumbai Saarthi360 ML Hackathon**.

## Repository

[LoanLens — GitHub Repository](https://github.com/VaishnaviPaygude96/LoanLens-ML-Hackathon)
