import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class FeatureEngineering1:
    def __init__(self, df: pd.DataFrame, target_column: str):
        self.df = df
        self.target = target_column
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    # ---------- Sampling and index setting ----------
    def sample_and_index(self, n=15000, index_col="telephone_number", random_state=42):
        self.df = self.df.sample(n=n, random_state=random_state)
        self.df.set_index(index_col, inplace=True)

    # ---------- Split into train/test ----------
    def split_data(self, test_size=0.2, random_state=42):
        X = self.df.drop(columns=[self.target])
        y = self.df[self.target]
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        return self.X_train, self.X_test, self.y_train, self.y_test

    # ---------- Preprocessing ----------
    def create_preprocessor(self, categorical_features=None):
        if categorical_features is None:
            categorical_features = [
                "tariff_desc",
                "customer_status",
                "lasttariff_m2",
                "lasttariff_m3",
                "lasttariff_m4",
                "lasttariff_m5",
                "lasttariff_m6",
            ]
        numerical_features = [
            col for col in self.X_train.columns if col not in categorical_features
        ]

        numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
        categorical_transformer = Pipeline(
            steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))]
        )

        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numerical_features),
                ("cat", categorical_transformer, categorical_features),
            ]
        )
        return self.preprocessor

    # ---------- Train model ----------
    def train_model(self):
        self.model = Pipeline(
            steps=[
                ("preprocessor", self.preprocessor),
                ("regressor", RandomForestRegressor(n_estimators=100, random_state=42)),
            ]
        )
        self.model.fit(self.X_train, self.y_train)
        return self.model

    # ---------- Evaluate ----------
    def evaluate(self):
        y_pred = self.model.predict(self.X_test)
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        score = self.model.score(self.X_test, self.y_test)
        print(f"R² score: {score}")
        print(f"RMSE: {rmse}")
        return score, rmse

    # ---------- Hyperparameter search ----------
    def hyperparameter_search(self, n_iter=10, cv=3):
        param_grid = {
            "regressor__n_estimators": [100, 200, 300],
            "regressor__max_depth": [None, 10, 20, 30],
            "regressor__min_samples_split": [2, 5, 10],
        }
        search = RandomizedSearchCV(
            self.model,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring="r2",
            n_jobs=-1,
            random_state=42,
        )
        search.fit(self.X_train, self.y_train)
        print("Best R² score:", search.best_score_)
        print("Best parameters:", search.best_params_)
