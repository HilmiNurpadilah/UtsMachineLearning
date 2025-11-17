from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model dan scaler
model = pickle.load(open("model_pass_fail.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    math = int(request.form["math"])
    reading = int(request.form["reading"])
    writing = int(request.form["writing"])

    # Data array
    data = np.array([[math, reading, writing]])

    # Scaling
    scaled = scaler.transform(data)

    # Prediksi
    prediction = model.predict(scaled)[0]
    avg_score = (math + reading + writing) / 3

    if prediction == 1:
        result = f"🎉 LULUS! (Rata-rata nilai: {avg_score:.2f})"
    else:
        result = f"❌ TIDAK LULUS (Rata-rata nilai: {avg_score:.2f})"

    return render_template("result.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
