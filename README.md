# Student Marks Prediction - Regression ML

A beginner-friendly machine learning project that predicts a student's final exam score from study-related factors.

## Features

- Linear regression baseline
- Train/test split with reproducible results
- Mean absolute error and R-squared evaluation
- Saved model artifact

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```bash
python src/train.py
```

The script generates a synthetic sample dataset, trains a model, prints evaluation metrics, and saves the model to `artifacts/student_marks_model.joblib`.

## Input features

- `study_hours`
- `attendance`
- `previous_score`
