"""Reusable training function. Normally invoked automatically by app.py; no CLI command needed."""
from pathlib import Path
import json
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Student_Marks.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "student_marks_model.joblib"

FEATURES = ["number_courses", "time_study"]
TARGET = "Marks"

def train_and_save():
    if not DATA.exists():
        raise FileNotFoundError(
            "Dataset not found at data/Student_Marks.csv. "
            "Add your original CSV with columns number_courses,time_study,Marks."
        )

    df = pd.read_csv(DATA)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df[FEATURES + [TARGET]].apply(pd.to_numeric, errors="coerce").dropna()
    df = df[(df[FEATURES] > 0).all(axis=1)]
    if len(df) < 10:
        raise ValueError("At least 10 valid records are required for automatic training.")

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Polynomial Regression (Degree 2)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression())
        ]),
        "Linear Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression())
        ]),
        "Ridge Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=1.0))
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", RandomForestRegressor(
                n_estimators=250, random_state=42, n_jobs=-1
            ))
        ]),
        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", GradientBoostingRegressor(random_state=42))
        ])
    }

    results, fitted = [], {}
    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        results.append({
            "model": name,
            "MAE": float(mean_absolute_error(y_test, pred)),
            "RMSE": float(mean_squared_error(y_test, pred) ** 0.5),
            "R2": float(r2_score(y_test, pred))
        })
        fitted[name] = estimator

    best = min(results, key=lambda row: row["MAE"])
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted[best["model"]], MODEL_PATH)
    (MODEL_DIR / "model_metrics.json").write_text(json.dumps({
        "selected_model": best["model"], "results": results
    }, indent=2), encoding="utf-8")
    return best["model"]
