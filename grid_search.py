import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GridSearchCV


def run_fine_tuned_grid_search():
    print("=== FINE TUNING GRID SEARCH ===")

    try:
        train = pd.read_csv('data/processed/train_processed.csv')
    except FileNotFoundError:
        print("Error: File 'data/processed/train_processed.csv' does not exist!")
        return

    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked',
                'Title', 'FamilySize', 'IsAlone', 'Deck', 'AgeClass', 'FamilySurvival']

    X = train[features]
    y = train['Survived'].astype(int)

    xgb_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')

    param_grid = {
        'n_estimators': [100, 150, 200],
        'learning_rate': [0.01, 0.03, 0.05],
        'max_depth': [3, 4, 5],
        'min_child_weight': [1, 2, 4],
        'subsample': [0.7, 0.8],
        'colsample_bytree': [0.7, 0.8],
        'reg_lambda': [5.0, 10.0, 15.0],
        'scale_pos_weight': [1, 1.3]
    }

    # Grid Search 5-fold
    grid_search = GridSearchCV(
        estimator=xgb_model,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,  # use all cores
        verbose=1
    )

    print("Searching...")
    grid_search.fit(X, y)

    print("\n=== RESULTS ===")
    print(f"Best accuracy on cross-validation: {grid_search.best_score_ * 100:.2f}%")
    print("\nNewer stable hyperparams:")
    for param, value in grid_search.best_params_.items():
        print(f"    '{param}': {value},")

if __name__ == "__main__":
    run_fine_tuned_grid_search()