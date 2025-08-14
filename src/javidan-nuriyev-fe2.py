import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from category_encoders import CatBoostEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


class FeatureEngineering2:
    def __init__(self, df: pd.DataFrame, target_column: str):
        self.df = df.copy()
        self.target = target_column
        self.model_pipeline = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    # ---------- Data cleaning ----------
    def clean_data(self):
        self.df = self.df[self.df["Stars"] != "Unrated"]
        self.df["Stars"] = self.df["Stars"].astype(float)
        self.df["Top_Ten_Binary"] = self.df["Top Ten"].notna().astype(int)

    # ---------- Train-test split ----------
    def split_data(self, test_size=0.2, random_state=42):
        X = self.df[["Brand", "Style", "Country", "Top_Ten_Binary"]]
        y = self.df[self.target]
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        return self.X_train, self.X_test, self.y_train, self.y_test

    # ---------- Preprocessing ----------
    def create_preprocessor(self):
        categorical_cols = ["Brand", "Style", "Country"]
        numeric_cols = ["Top_Ten_Binary"]

        categorical_pipeline = Pipeline(
            [("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", CatBoostEncoder())]
        )

        numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="mean"))])

        self.preprocessor = ColumnTransformer(
            [
                ("cat", categorical_pipeline, categorical_cols),
                ("num", numeric_pipeline, numeric_cols),
            ]
        )
        return self.preprocessor

    # ---------- Train model ----------
    def train_model(self):
        self.model_pipeline = Pipeline(
            [
                ("preprocess", self.preprocessor),
                ("model", CatBoostRegressor(verbose=0, random_state=42)),
            ]
        )
        self.model_pipeline.fit(self.X_train, self.y_train)
        return self.model_pipeline

    # ---------- Evaluate ----------
    def evaluate(self):
        y_pred = self.model_pipeline.predict(self.X_test)
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        r2 = r2_score(self.y_test, y_pred)
        print(f"R² score: {r2}")
        print(f"RMSE: {rmse}")
        return r2, rmse
