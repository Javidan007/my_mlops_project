import matplotlib.pyplot as plt
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier


class TrainModel:
    def __init__(self, df: pd.DataFrame, target_column: str):
        self.df = df.copy()
        self.target = target_column
        self.pipeline = None
        self.preprocessor = None
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    # ---------- Preprocessing ----------
    def feature_engineering(self):
        # Example feature engineering from your notebook
        self.df["tenure_years"] = self.df["tenure"] / 365
        self.df["age_dev"] = pd.to_numeric(self.df["age_dev"], errors="coerce")
        self.df["device_age_ratio"] = self.df["age_dev"] / (self.df["tenure"] + 1)
        self.df["device_man_os"] = (
            self.df["dev_man"].astype(str) + "_" + self.df["device_os_name"].astype(str)
        )
        self.df.drop(columns=["telephone_number"], inplace=True)

    # ---------- Split ----------
    def split_data(self, test_size=0.2, random_state=42):
        X = self.df.drop(columns=[self.target])
        y = self.df[self.target]
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, shuffle=True
        )
        return self.X_train, self.X_test, self.y_train, self.y_test

    # ---------- Preprocessor ----------
    def create_preprocessor(self):
        cat_cols = self.X_train.select_dtypes(include=["object"]).columns.tolist()
        num_cols = self.X_train.select_dtypes(exclude=["object"]).columns.tolist()
        num_cols.remove(self.target) if self.target in num_cols else None

        num_transformer = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
        )
        cat_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]
        )

        self.preprocessor = ColumnTransformer(
            transformers=[("num", num_transformer, num_cols), ("cat", cat_transformer, cat_cols)]
        )
        return self.preprocessor

    # ---------- Train model ----------
    def train_model(self):
        xgb_clf = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            use_label_encoder=False,
            random_state=42,
        )
        self.pipeline = Pipeline(
            steps=[("preprocessor", self.preprocessor), ("classifier", xgb_clf)]
        )
        self.pipeline.fit(self.X_train, self.y_train)
        self.model = self.pipeline
        return self.model

    # ---------- Hyperparameter tuning ----------
    def grid_search(self, param_grid=None, cv=3):
        if param_grid is None:
            param_grid = {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5, 7],
                "classifier__learning_rate": [0.05, 0.1, 0.2],
                "classifier__subsample": [0.8, 1],
                "classifier__colsample_bytree": [0.8, 1],
            }
        grid_search = GridSearchCV(
            self.pipeline, param_grid, cv=cv, scoring="f1", verbose=2, n_jobs=-1
        )
        grid_search.fit(self.X_train, self.y_train)
        self.model = grid_search.best_estimator_
        print("Best Parameters:", grid_search.best_params_)
        return self.model

    # ---------- Evaluate ----------
    def evaluate(self):
        y_pred = self.model.predict(self.X_test)
        print("\nClassification Report:\n", classification_report(self.y_test, y_pred))
        print("\nConfusion Matrix:\n", confusion_matrix(self.y_test, y_pred))

    # ---------- Feature importance ----------
    def plot_feature_importance(self, top_n=15):
        xgb_model = self.model.named_steps["classifier"]
        plt.figure(figsize=(10, 6))
        xgb.plot_importance(xgb_model, max_num_features=top_n)
        plt.title(f"Top {top_n} Feature Importances")
        plt.show()
