import pandas as pd
import numpy as np


def preprocess_titanic(train_path='data/raw/train.csv', test_path='data/raw/test.csv'):
    # load data
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    test['Survived'] = np.nan

    # concat for feature engineering
    df = pd.concat([train, test], sort=False).reset_index(drop=True)

    # Title
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\\.', expand=False)
    title_mapping = {
        "Mr": 0, "Miss": 1, "Mrs": 2, "Master": 3, "Dr": 4, "Rev": 4,
        "Col": 4, "Major": 4, "Mlle": 1, "Countess": 4, "Ms": 1, "Lady": 4,
        "Jonkheer": 4, "Don": 4, "Mme": 2, "Capt": 4, "Sir": 4, "Dona": 4
    }
    df['Title'] = df['Title'].map(title_mapping).fillna(0).astype(int)

    # Sex
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

    # Age
    df['Age'] = df.groupby(['Title', 'Pclass'])['Age'].transform(lambda x: x.fillna(x.median()))

    # AgeClass
    df['AgeClass'] = df['Age'] * df['Pclass']

    # Embarked and Fare
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
    df['Fare'] = df.groupby('Pclass')['Fare'].transform(lambda x: x.fillna(x.median()))

    # Deck
    df['Cabin'] = df['Cabin'].fillna('U')
    df['Deck'] = df['Cabin'].str[0]
    deck_mapping = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'U': 0, 'T': 0}
    df['Deck'] = df['Deck'].map(deck_mapping).fillna(0).astype(int)

    # FamilySize & IsAlone
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

    # FamilySurvival rate using Surname and Fare
    df['Surname'] = df['Name'].str.split(',').str[0]
    df['FamilyGroup'] = df['Surname'] + "_" + df['Fare'].astype(str)

    # Survival rate in a group (Default 0.5)
    df['FamilySurvival'] = 0.5

    # Group per surname and fare
    for grp, grp_df in df.groupby('FamilyGroup'):
        if len(grp_df) > 1:
            for idx, row in grp_df.iterrows():
                ostali_clanovi = grp_df.drop(idx)
                if ostali_clanovi['Survived'].max() == 1.0:
                    df.at[idx, 'FamilySurvival'] = 1.0
                elif ostali_clanovi['Survived'].min() == 0.0:
                    df.at[idx, 'FamilySurvival'] = 0.0

    # Group per ticket number
    for grp, grp_df in df.groupby('Ticket'):
        if len(grp_df) > 1:
            for idx, row in grp_df.iterrows():
                ostali_clanovi = grp_df.drop(idx)
                if ostali_clanovi['Survived'].max() == 1.0:
                    df.at[idx, 'FamilySurvival'] = 1.0
                elif ostali_clanovi['Survived'].min() == 0.0:
                    df.at[idx, 'FamilySurvival'] = 0.0

    train_processed = df[df['Survived'].notnull()].copy()
    test_processed = df[df['Survived'].isnull()].copy()

    # 13 features that we will use (Dodan 'IsAlone')
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked',
                'Title', 'FamilySize', 'IsAlone', 'Deck', 'AgeClass', 'FamilySurvival']

    # save data
    train_processed[['PassengerId', 'Survived'] + features].to_csv('data/processed/train_processed.csv', index=False)
    test_processed[['PassengerId'] + features].to_csv('data/processed/test_processed.csv', index=False)


if __name__ == "__main__":
    preprocess_titanic()