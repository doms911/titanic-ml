import pandas as pd
import xgboost as xgb
import os


def train_and_submit():
    train = pd.read_csv('data/processed/train_processed.csv')
    test = pd.read_csv('data/processed/test_processed.csv')

    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked',
                'Title', 'FamilySize', 'IsAlone', 'Deck', 'AgeClass', 'FamilySurvival']

    X_train = train[features]
    y_train = train['Survived'].astype(int)
    X_test = test[features]

    print(f"Training XGBoost model on {X_train.shape[0]} travelers with {X_train.shape[1]} features...")

    # Optimized hyperparameters
    model = xgb.XGBClassifier(
        colsample_bytree=0.8,
        gamma=0,
        learning_rate=0.01,
        max_depth=5,
        min_child_weight=2,
        n_estimators=100,         # slight increase for better convergence
        subsample=0.8,
        reg_lambda=5.0,
        scale_pos_weight=1,     # class balancing
        random_state=42,
        eval_metric='logloss'
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    os.makedirs('submissions', exist_ok=True)

    submission = pd.DataFrame({
        "PassengerId": test['PassengerId'],
        "Survived": predictions
    })

    output_path = 'submissions/submission_final.csv'
    submission.to_csv(output_path, index=False)

    print(f"Submission file saved to: '{output_path}'")


if __name__ == '__main__':
    train_and_submit()