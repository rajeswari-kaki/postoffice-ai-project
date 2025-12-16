from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Trained model & vectorizer load చేయడం
model = joblib.load("model/postoffice_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        address = request.form["address"]       # User input
        vec = vectorizer.transform([address])   # Text vectorization
        prediction = model.predict(vec)         # AI prediction
        return render_template("index.html", result=prediction[0])
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
