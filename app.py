from pathlib import Path
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "student_marks_model.joblib"
app = Flask(__name__)
model = None
startup_error = None

def load_or_train_model():
    """Load existing estimator; otherwise train automatically from the supplied CSV."""
    global model, startup_error
    if MODEL_PATH.exists():
        try:
            model = joblib.load(MODEL_PATH)
            startup_error = None
            return
        except Exception as exc:
            startup_error = f"Could not load saved model: {exc}"

    try:
        from train_model import train_and_save
        selected = train_and_save()
        model = joblib.load(MODEL_PATH)
        startup_error = None
        app.logger.info("Automatically trained and loaded: %s", selected)
    except Exception as exc:
        model = None
        startup_error = str(exc)
        app.logger.warning("Model is not ready: %s", startup_error)

# No separate training command is required. Training happens at app startup
# if no trained estimator is already saved.
load_or_train_model()

@app.get("/")
def index():
    return render_template("index.html")

@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "message": "Model ready" if model is not None else startup_error
    })

@app.post("/api/predict")
def predict():
    if model is None:
        return jsonify({
            "error": "Prediction model is not ready. " + (startup_error or
            "Check that data/student_scores.csv exists and has the required columns.")
        }), 503

    payload = request.get_json(silent=True) or request.form
    try:
        number_courses = float(payload["number_courses"])
        time_study = float(payload["time_study"])
        if not np.isfinite(number_courses) or not np.isfinite(time_study):
            raise ValueError("Enter valid finite numbers.")
        if number_courses <= 0 or time_study <= 0:
            raise ValueError("Both values must be greater than zero.")
        if number_courses > 30:
            raise ValueError("Number of courses must be 30 or fewer.")
        if time_study > 24:
            raise ValueError("Study time must be 24 hours or fewer.")

        predicted_marks = float(model.predict([[number_courses, time_study]])[0])
        return jsonify({
            "predicted_marks": round(predicted_marks, 2),
            "message": "Prediction generated successfully"
        })
    except KeyError as exc:
        return jsonify({"error": f"Missing field: {exc.args[0]}"}), 400
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Prediction error")
        return jsonify({"error": "Prediction failed. Check server logs."}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
