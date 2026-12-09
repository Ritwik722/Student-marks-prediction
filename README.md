<div align="center">

# 🎓 GradePilot — Student Marks Prediction

**An end-to-end regression project: exploratory analysis, model comparison, and a Flask web app + REST API that predicts a student's marks from the number of courses and daily study time.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x%20%7C%203.x-150458?logo=pandas&logoColor=white)

</div>

---

## 📌 Overview

GradePilot answers one question: *given how many courses a student takes and how many hours they study per day, what marks should we expect?*

The repository contains the complete workflow:

1. **EDA and model comparison** in a Jupyter notebook (8 regression models).
2. **A reusable training module** (`train_model.py`) that builds, evaluates and saves the best model.
3. **A Flask application** (`app.py`) that serves a web UI and a JSON API. If no saved model is found, it trains one automatically at startup.

## ✨ Key Features

- **Automatic model selection**: five candidate pipelines are trained and the one with the lowest test MAE is saved with `joblib`.
- **Leak-safe pipelines**: imputation, polynomial expansion and scaling live inside scikit-learn `Pipeline` objects, so they are fitted on training data only.
- **Input validation**: the API rejects missing, non-numeric, non-finite and out-of-range values with clear error messages.
- **REST API + web UI**: dark-themed single-page interface backed by `/api/predict` and `/api/health`.
- **Self-healing startup**: a missing or unreadable model triggers retraining from `data/Student_Marks.csv`.
- **Documented experiments**: metrics are written to `models/model_metrics.json`; plots are in `images/`.

## 📊 Dataset

| Property | Value |
|---|---|
| File | `data/Student_Marks.csv` |
| Rows × columns | 100 × 3 |
| Missing values / duplicates | 0 / 0 |
| Features | `number_courses` (integer, 3–8), `time_study` (hours, 0.096–7.957) |
| Target | `Marks` (5.61–55.30, mean 24.42) |

**Correlation with `Marks`:** `time_study` = **0.94**, `number_courses` = **0.42**. The two features are weakly correlated with each other (0.20), so there is little multicollinearity.

<div align="center">
<img src="images/correlation_heatmap.png" alt="Correlation heatmap" width="560">
</div>

## 🧪 Methodology

| Step | Detail |
|---|---|
| Split | 80 / 20 hold-out, `random_state=42` (80 train / 20 test rows) |
| Cleaning | Coerce to numeric, drop nulls, keep rows where all features are `> 0` |
| Models in the app | Polynomial Regression (deg 2), Linear Regression, Ridge (deg 2 features), Random Forest (250 trees), Gradient Boosting |
| Additional models in the notebook | Lasso, KNN, SVR |
| Selection metric | Lowest **MAE** on the hold-out set |
| Reported metrics | MAE, RMSE, R² |
| Persistence | Best pipeline → `models/student_marks_model.joblib`; metrics → `models/model_metrics.json` |

## 🏆 Results

Hold-out results from `models/model_metrics.json` (20 test rows):

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| **Polynomial Regression (deg 2)** ✅ | **0.228** | **0.285** | **0.9997** |
| Ridge Regression (deg 2) | 0.550 | 0.636 | 0.9985 |
| Gradient Boosting | 0.961 | 1.094 | 0.9955 |
| Random Forest | 1.276 | 1.491 | 0.9915 |
| Linear Regression | 3.079 | 3.768 | 0.9460 |

Because 20 rows is a small test set, the ranking was re-checked with **5 × 5 repeated K-fold cross-validation** on all 100 rows. The winner is unchanged:

| Model | CV MAE (mean ± std) | CV R² |
|---|---:|---:|
| **Polynomial Regression (deg 2)** | **0.239 ± 0.032** | **0.9996** |
| Ridge Regression (deg 2) | 0.517 ± 0.092 | 0.9976 |
| Gradient Boosting | 0.962 ± 0.171 | 0.9906 |
| Random Forest | 1.222 ± 0.252 | 0.9845 |
| Linear Regression | 3.158 ± 0.330 | 0.9258 |

**Why polynomial regression wins:** the relationship between study time and marks is clearly non-linear. A plain linear model leaves about 3 marks of average error, while adding squared and interaction terms removes almost all of it. Fitted on raw features, the quadratic term in `time_study` dominates, i.e. marks grow faster than linearly with study hours.

<div align="center">
<img src="images/actual_vs_predicted.png" alt="Actual vs predicted marks" width="440">
<img src="images/model_comparison.png" alt="Model comparison by R²" width="520">
</div>

> **Interpretation note:** an R² of 0.9996 on 100 rows means this dataset is almost noise-free. Real student outcomes depend on many more factors (prior performance, attendance, sleep, course difficulty), so these figures describe how well the model fits *this* dataset, not how accurately it would predict real students.

## 📂 Project Structure

```
Student-marks-prediction/
├── app.py                          # Flask app: routes, validation, load-or-train logic
├── train_model.py                  # train_and_save(): candidates, evaluation, persistence
├── requirements.txt
├── data/
│   └── Student_Marks.csv           # 100-row labelled dataset
├── models/
│   ├── student_marks_model.joblib  # Saved best pipeline
│   ├── model_metrics.json          # Metrics for all candidate models
│   └── uploaded_model_metrics.pkl  # Metrics-only pickle from the notebook (not a model)
├── notebooks/
│   └── Student-marks-prediction.ipynb   # EDA + 8-model comparison + plots
├── images/                         # Heatmap, model comparison, actual-vs-predicted
├── templates/index.html            # Web UI
└── static/                         # app.js (fetch logic), style.css
```

## 🚀 Getting Started

**Prerequisites:** Python 3.11+ and `pip`.

```bash
# 1. Clone
git clone https://github.com/Ritwik722/Student-marks-prediction.git
cd Student-marks-prediction

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python app.py
```

Open **http://127.0.0.1:5000**.

### Retraining

`train_model.py` exposes a function only (it has no command-line entry point). To retrain after changing the data, delete the saved model and restart the app:

```bash
rm models/student_marks_model.joblib      # Windows: del models\student_marks_model.joblib
python app.py
```

To retrain without starting the server:

```bash
python -c "from train_model import train_and_save; print(train_and_save())"
```

### Using your own dataset

Replace `data/Student_Marks.csv` with a file that has exactly these columns (at least 10 valid rows):

```csv
number_courses,time_study,Marks
3,4.508,19.202
4,0.096,7.734
```

### Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `InconsistentVersionWarning`, or `/api/predict` returns *"Prediction failed"* | The saved `.joblib` was created with scikit-learn **1.6.1**; a newer installed version cannot reliably unpickle it | Retrain (steps above), or `pip install "scikit-learn==1.6.1"` |
| *"Prediction model is not ready"* (HTTP 503) | Dataset missing or malformed, so startup training failed | Check `data/Student_Marks.csv` and its column names |

## 🔌 API Reference

### `GET /api/health`

```json
{ "status": "ok", "model_loaded": true, "message": "Model ready" }
```

### `POST /api/predict`

Accepts JSON (or form data).

| Field | Type | Constraint |
|---|---|---|
| `number_courses` | number | `> 0` and `≤ 30` |
| `time_study` | number | `> 0` and `≤ 24` (hours per day) |

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"number_courses": 4, "time_study": 3.5}'
```

```json
{ "message": "Prediction generated successfully", "predicted_marks": 15.53 }
```

| Status | Meaning |
|---|---|
| `200` | Prediction returned |
| `400` | Missing field, non-numeric value, or value outside the allowed range |
| `503` | Model not available |
| `500` | Unexpected prediction error (see server logs) |

## ⚠️ Limitations

- **Narrow training range.** The model has only seen 3–8 courses and 0.1–8 study hours. The API accepts larger values, but predictions outside the training range are extrapolations, and a quadratic model can extrapolate poorly.
- **Two features only.** Real academic performance depends on many more variables.
- **Small dataset.** 100 rows, nearly noise-free; metrics will not transfer to real-world data.
- **Pickle security.** Only load `joblib`/pickle files you trust.
- **Serving.** `python app.py` uses Flask's development server. For production, use a WSGI server (Gunicorn, Waitress) behind HTTPS.

## 🗺️ Roadmap

- [ ] Pin `scikit-learn` to the version used for the committed model
- [ ] Add UI screenshots to this README
- [ ] Warn in the UI/API when inputs fall outside the training range
- [ ] Add unit tests for validation and the training pipeline
- [ ] Add cross-validation to `train_model.py` and select models on CV rather than a single split
- [ ] Containerize with Docker and deploy

## 🛠️ Tech Stack

Python · Flask · scikit-learn · pandas · NumPy · joblib · Jupyter · Matplotlib · Seaborn · HTML/CSS/JavaScript

## 👤 Author

**Ritwik Suneliya**
GitHub: [@Ritwik722](https://github.com/Ritwik722) · Portfolio: [ritwik-portfolio-new.netlify.app](https://ritwik-portfolio-new.netlify.app)

---

<div align="center">⭐ If this project helped you, consider starring the repository.</div>
