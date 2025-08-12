from flask import Flask, request, render_template
import pickle
import numpy as np

application = Flask(__name__)
app = application

# Load model and scaler
ridge_model = pickle.load(open("ridge.pkl", "rb"))
standard_scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predicted_data", methods=["GET","POST"])
def predict_datapoint():
    if request.method == "POST":
        Temperature = float(request.form.get("Temperature"))
        RH = float(request.form.get("RH"))
        Ws = float(request.form.get("Ws"))
        Rain = float(request.form.get("Rain"))
        FFMC = float(request.form.get("FFMC"))
        DMC = float(request.form.get("DMC"))
        ISI = float(request.form.get("ISI"))
        Classes = float(request.form.get("Classes"))
        Region = float(request.form.get("Region"))

        # Scale data
       # Suppose the 5 missing features are Extra1..Extra5
        extra_features = [0, 0, 0, 0, 0]  # default or computed values
        new_scaled_data = standard_scaler.transform(
       [[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region] + extra_features])

        # Prediction
        result = ridge_model.predict(new_scaled_data)

        return render_template("home.html", result=result[0])
    
    return render_template("home.html", result=None)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0")
