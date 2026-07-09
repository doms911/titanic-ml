# Kaggle Titanic: Machine Learning from Disaster 🚢

This repository contains a machine learning pipeline for Kaggle's classic **Titanic: Machine Learning from Disaster** competition. The project transitions from initial exploratory research in Jupyter Notebooks to a modular Python architecture focused on robust engineering, strict cross-validation, and hyperparameter optimization using XGBoost.

## Performance & Results

* **Best Cross-Validation Score (5-Fold CV):** 85.41%
* **Kaggle Public Leaderboard Score:** `0.80143` * **Leaderboard Placement:** `Top 5%` (`674` out of `12673` participants)

---

## Key Engineering Highlights

### 1. Eliminating Data Leakage (Target Leakage)
Early iterations suffered from **Data Leakage** during the calculation of family survival rates, causing an overly optimistic local CV score (~87.8%) that collapsed on the actual test set.
The pipeline was refactored to calculate the `FamilySurvival` feature strictly by looking at *other* members of the family group (derived from `Surname` + `Fare`) across the combined dataset, ensuring the model cannot accidentally peek at its own target during cross-validation. This successfully aligned local validation with the Kaggle Leaderboard.

### 2. Feature Engineering
The model utilizes **12 highly predictive features**:
* **Demographics:** `Sex`, `Age`, `Title` (extracted from Name), `AgeClass` (`Age` * `Pclass`).
* **Socio-Economic:** `Pclass`, `Fare`, `Deck` (extracted from Cabin code).
* **Family & Groups:** `SibSp`, `Parch`, `FamilySize`, and the advanced `FamilySurvival` metric.
* **Embarkation:** `Embarked` (mapped and imputed).

### 3. Hyperparameter Tuning (Grid Search)
To combat overfitting on a small dataset (891 rows), extensive Grid Search was deployed to aggressively regularize the **XGBoost Classifier**. Moving away from deep trees and high subsampling, the optimal model relies on shallower trees (`max_depth=4`), a conservative learning rate (`0.05`), and tuned row/column subsampling to maximize generalization.


---

## Project Structure

```text
titanic-ml/
├── data/
│   ├── raw/
│   │   ├── train.csv           # Original Kaggle training data
│   │   └── test.csv            # Original Kaggle test data
│   └── processed/
│       ├── train_processed.csv # Cleaned features for training
│       └── test_processed.csv  # Cleaned features for prediction
├── submissions/
│   └── submission_final.csv    # Final output file ready for Kaggle upload
├── preprocess.py               # Feature engineering & data isolation script
├── train.py                    # Model training and prediction script
├── grid_search.py              # Hyperparameter optimization script
├── run_pipeline.py             # Main entry point to run the entire pipeline
└── env/                        # Python virtual environment

```


## Getting Started & Usage

### 1. Prerequisites

Ensure you have Python 3.7+ installed and your virtual environment activated. Install the required dependencies:

```bash
pip install pandas numpy xgboost scikit-learn

```

### 2. Running the Complete Pipeline

To clean the raw data, execute feature engineering, train the optimized XGBoost model, and export the submission file all in one go, run:

```bash
python run_pipeline.py

```

The final predictions will be generated instantly in `submissions/submission_final.csv`.

### 3. Tuning Hyperparameters

If you modify the features or want to run a new search space across the updated data:

```bash
python grid_search.py
```
