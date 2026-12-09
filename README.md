<div align="center">

# 🎓 GradePilot — Student Marks Prediction

**A regression-based machine learning web app that predicts a student's marks from the number of courses taken and daily study time.**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-black?logo=flask)
![Status](https://img.shields.io/badge/status-active-brightgreen)

</div>

---

## 📌 Overview

GradePilot takes two inputs about a student, **number of courses** and **study time**, and returns a predicted **marks** value. It is a supervised regression problem wrapped in a lightweight Flask application with a REST API and an HTML/CSS/JavaScript front end.

The project covers the full workflow: data loading, exploratory analysis, training and comparing several regression models, selecting the best by MAE, persisting the model, and serving predictions.

## ✨ Features

- **Automatic model setup**: on first launch the app trains candidate regression models, selects the one with the **lowest MAE**, and saves it. No separate training command is needed.
- **Model persistence**: the selected model is stored with `joblib` and reused on every later start, so there is no retraining overhead.
- **Web interface**: simple form-based UI built with HTML, CSS and JavaScript.
- **REST API**: JSON endpoints for health checks and predictions.
- **Reproducible retraining**: replace the dataset, delete the saved model, restart.

## 🧠 Problem Statement

| Item | Detail |
|---|---|
| Task | Supervised regression |
| Features | `number_courses`, `time_study` |
| Target | `Marks` |
| Model selection metric | Mean Absolute Error (MAE) |
| Also reported | R² score |

## 🛠️ Tech Stack

- **Language:** Python
- **ML:** scikit-learn, pandas, NumPy, joblib
- **Backend:** Flask
- **Frontend:** HTML, CSS, JavaScript

## 📂 Project Structure

```
Student-marks-prediction/
├── data/
│   └── student_scores.csv      # Labelled training dataset
├── models/
│   └── student_marks_model.joblib   # Saved model (auto-generated)
├── static/                     # CSS / JS assets
├── templates/                  # HTML templates
├── app.py                      # Flask app + automatic model setup
├── train_model.py              # Optional standalone training script
├── requirements.txt
└── README.md
```

## 📊 Results

The best model identified during experimentation was **Polynomial Regression (degree 2)**:

| Metric | Value |
|---|---|
| MAE | 0.2278 |
| R² | 0.9997 |

> **Note:** These figures come from the original experiment. An R² this close to 1 usually indicates a dataset with a very strong, near-deterministic relationship between features and target, so treat it as a result on *this* dataset rather than a guarantee of real-world accuracy. Re-run the pipeline on your own data to reproduce or update the numbers.

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or later
- `pip`

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Ritwik722/Student-marks-prediction.git
cd Student-marks-prediction

# 2. Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Dataset

Place your labelled dataset at `data/student_scores.csv` with these exact headers:

```csv
number_courses,time_study,Marks
3,2.5,25
4,4.0,42
5,6.5,67
6,8.0,82
```

The rows above only illustrate the format. A minimum of **10 valid records** is required; more data gives a more reliable model.

### Run the app

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

On first launch the app trains and saves the model automatically. To retrain after changing the dataset, delete `models/student_marks_model.joblib` and restart.

## 🔌 API Reference

### `GET /api/health`

Returns the service status.

### `POST /api/predict`

**Request**

```json
{
  "number_courses": 4,
  "time_study": 3.5
}
```

**Response**

```json
{
  "predicted_marks": 38.42
}
```

*(Example values shown for format only.)* The output scale follows the `Marks` column of your dataset.

**cURL example**

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"number_courses": 4, "time_study": 3.5}'
```

## ⚠️ Limitations

- Only two input features; real academic performance depends on many more factors (attendance, prior grades, etc.).
- Accuracy is bounded by the quality and representativeness of the training data.
- Intended for learning and demonstration, not for high-stakes academic decisions.

## 🔒 Security Notes

- Only load `joblib`/pickle files from trusted sources.
- For production use, run behind a production WSGI server (e.g., Gunicorn or Waitress), enable HTTPS, and keep Flask debug mode **off**.

## 🗺️ Roadmap

- [ ] Add screenshots / demo GIF
- [ ] Add cross-validation and a model comparison table
- [ ] Add input validation and unit tests
- [ ] Containerize with Docker and deploy

## 🤝 Contributing

Issues and pull requests are welcome. Please open an issue first to discuss significant changes.

## 👤 Author

**Ritwik Suneliya**
- GitHub: [@Ritwik722](https://github.com/Ritwik722)
- Portfolio: [ritwik-portfolio-new.netlify.app](https://ritwik-portfolio-new.netlify.app)

---

<div align="center">⭐ If you found this project useful, consider giving it a star.</div>
