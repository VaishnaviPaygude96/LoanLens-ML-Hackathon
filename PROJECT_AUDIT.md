# Project audit

## Repository deliverables

- [x] Preserve existing classification notebooks and the original `data/raw/loanlens_sample_submission.csv` template.
- [x] Add the earlier team EDA notebook to the current branch without replacing existing work.
- [x] Add shared feature engineering and preprocessing with dynamic numeric/categorical detection, fold-local fitting, and a raw-score-missingness `is_new_to_credit` flag joined by ID.
- [x] Add regression and classification model comparisons with five-fold cross-validation.
- [x] Include regression family, tree, bagging, random forest, AdaBoost, gradient boosting, optional XGBoost, and ANN/MLP candidates.
- [x] Add an ANN regression walkthrough with feature dimensions inferred from the encoded training matrix.
- [x] Replace the ANN classification comparison's fixed XGBoost metric row with a live same-split comparison.
- [x] Add final prediction and submission generation to a new output path.
- [x] Add model card, requirements, README setup instructions, and a Streamlit prediction app.

## Review notes

- The current main branch already contains the ensemble classification notebook and ANN classification notebook; these were retained.
- The local untracked `04_Regression_Pratik (1).ipynb` was preserved without edits. Its dataset filenames do not match the current repository paths, so use the new notebooks or adjust a copy before running it.
- `loanlens_sample_submission.csv` remains a template. New predictions are written to `submissions/loanlens_final_submission.csv`.
- The shared pipeline selects regression by five-fold RMSE and classification by five-fold ROC-AUC. The classification comparison reports a validation threshold that maximizes F1; the final output remains probabilities.

## Actions still needed outside this local code review

- Install `requirements.txt`, run the notebooks/pipeline, and review the generated metrics, predictions, and artifacts in the user's Python or Colab environment.
- Upload the new final CSV to the Saartthi360 leaderboard and check whether it reaches the target score. The screenshots show checkpoint 1 and checkpoint 2 as proved live, while checkpoint 3 is still marked to do; a local repository change cannot mark that external checkpoint complete.
- Submit any required proof through Saartthi360 after reviewing the generated result. No external submission or score claim is made by this repository update.

## Current verification status

The requirements installed successfully in an isolated Python 3.12 environment (`pandas 2.3.3`, `scikit-learn 1.10.0`, `xgboost 3.4.1`, and Jupyter 1.1.1). TensorFlow 2.22.0 remains installed from an earlier dependency attempt but is no longer listed in `requirements.txt`; Windows Application Control blocks imports of compiled scikit-learn and TensorFlow modules from both the temporary environment and the repository `.venv`. The notebooks and model pipeline have therefore not been executed, and no model metrics or leaderboard outcomes are claimed. The `.venv/` environment is ignored by Git.

