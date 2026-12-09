# GradePilot — Student Marks Prediction (Automatic Model Setup)

Flask + HTML/CSS/JavaScript app predicting `Marks` from:
- `number_courses`
- `time_study`

## No separate training command

You do **not** need to run `python train_model.py`.

1. Put your original labelled dataset at `data/student_scores.csv`.
2. Install packages once: `pip install -r requirements.txt`
3. Start the app: `python app.py`

When Flask starts, it:
- loads `models/student_marks_model.joblib` if already available; otherwise
- automatically trains candidate regression models from `data/student_scores.csv`,
  selects the model with the lowest MAE, saves it, and loads it.

The next time you start the app, it loads the saved model without retraining.
If you replace/update the CSV and want the model to learn from the new data, delete
`models/student_marks_model.joblib` and restart the app. The app will then train again.

## Important limitation of the supplied PKL

`Student Marks.pkl` was inspected and is a Pandas Series containing only:
- Model: Polynomial Regression (Degree 2)
- MAE: 0.22776
- R2 Score: 0.999691

It is **not a fitted estimator** and cannot produce predictions. Metrics do not contain
the model coefficients or fitted parameters. Therefore, the original labelled dataset
is required at least once to create the deployable estimator. No application can
reconstruct a trained model from those evaluation metrics alone.

## Dataset format

Create `data/student_scores.csv` with these exact headers:

```csv
number_courses,time_study,Marks
3,2.5,25
4,4.0,42
5,6.5,67
6,8.0,82
```

These rows illustrate the format only. Replace them with your real data; they are not
the source of the reported metrics and should not be used to claim model accuracy.
At least 10 valid records are required; more representative records are strongly recommended.

## Setup (Windows)

```bash
python -m venv venv
venv\\Scripts\\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

## API

`GET /api/health`

`POST /api/predict`

```json
{
  "number_courses": 4,
  "time_study": 3.5
}
```

The returned `predicted_marks` is an estimate from the fitted model. Its scale follows
the `Marks` target in your dataset.

## Security and deployment

Only load trusted joblib/pickle artifacts. For public production deployment, use a
production WSGI server, configure allowed hosts and HTTPS, and keep debug disabled.
