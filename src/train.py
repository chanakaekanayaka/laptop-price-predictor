"""Train the laptop price model and save it to models/pipeline.pkl.

Reproduces the final pipeline from notebooks/01_eda.ipynb so the model can be
rebuilt with whatever scikit-learn version is installed:

    python src/train.py
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent.parent
DATA_PATH = ROOT / 'data' / 'laptop_data_cleaned.csv'
MODEL_PATH = ROOT / 'models' / 'pipeline.pkl'

CATEGORICAL_COLS = ['Company', 'TypeName', 'Cpu_brand', 'Gpu_brand', 'Os']
NUMERICAL_COLS = ['Ram', 'Weight', 'Ppi', 'HDD', 'SSD']


def build_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'),
             CATEGORICAL_COLS),
            ('num', StandardScaler(), NUMERICAL_COLS),
        ],
        remainder='passthrough',
    )
    return Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(
            n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)),
    ])


def main():
    df = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X = df.drop('Price', axis=1)
    y = df['Price']  # already log-transformed

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    print(f"Test R2 (log price): {r2_score(y_test, y_pred):.4f}")
    print(f"Test MAE (Rs.):      "
          f"{mean_absolute_error(np.exp(y_test), np.exp(y_pred)):,.0f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(pipe, f)
    print(f"Saved to {MODEL_PATH}")


if __name__ == '__main__':
    main()
