const form = document.getElementById("predict-form");
const button = document.getElementById("predict-btn");
const errorBox = document.getElementById("error");
const statusText = document.getElementById("api-status");
const emptyResult = document.getElementById("empty-result");
const result = document.getElementById("result");
const score = document.getElementById("score");

async function checkApi() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    statusText.textContent = data.model_loaded ? "Prediction model online" : "Model needs training";
  } catch {
    statusText.textContent = "API connection unavailable";
  }
}
checkApi();

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.textContent = "";
  button.disabled = true;
  button.querySelector("span").textContent = "Predicting…";

  const payload = {
    number_courses: document.getElementById("number_courses").value,
    time_study: document.getElementById("time_study").value
  };

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Prediction request failed.");

    score.textContent = Number(data.predicted_marks).toLocaleString("en-IN", {
      maximumFractionDigits: 2
    });
    emptyResult.classList.add("hidden");
    result.classList.remove("hidden");
    statusText.textContent = "Prediction generated successfully";
  } catch (err) {
    errorBox.textContent = err.message;
  } finally {
    button.disabled = false;
    button.querySelector("span").textContent = "Predict my marks";
  }
});
