from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


def create_sample_data(rows: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    study_hours = rng.uniform(1, 10, rows)
    attendance = rng.uniform(50, 100, rows)
    previous_score = rng.uniform(35, 95, rows)
    noise = rng.normal(0, 4, rows)

    final_score = (
        5
        + 2.5 * study_hours
        + 0.35 * attendance
        + 0.35 * previous_score
        + noise
    )

    return pd.DataFrame(
        {
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_score": previous_score,
            "final_score": np.clip(final_score, 0, 100),
        }
    )


def train() -> tuple[LinearRegression, float, float]:
    data = create_sample_data()
    features = ["study_hours", "attendance", "previous_score"]
    X = data[features]
    y = data["final_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    artifact_dir = Path("artifacts")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact_dir / "student_marks_model.joblib")

    return model, mae, r2


if __name__ == "__main__":
    _, mae, r2 = train()
    print(f"Mean absolute error: {mae:.2f}")
    print(f"R-squared: {r2:.4f}")
