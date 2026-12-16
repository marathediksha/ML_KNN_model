import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

with open(Path(__file__).parent / "knn_model.pkl", "rb") as f:
    model = pickle.load(f)

# name: (lowest allowed, highest allowed)
LIMITS = {"cgpa": (0, 10), "iq": (1, 300)}


@app.route("/", methods=["GET", "POST"])
def home():
    values, result, error = {}, None, None

    if request.method == "POST":
        values = request.form
        try:
            row = {name: float(request.form[name]) for name in LIMITS}
            for name, (low, high) in LIMITS.items():
                if not low <= row[name] <= high:
                    raise ValueError
        except (KeyError, ValueError):
            error = "Enter a CGPA from 0 to 10 and an IQ from 1 to 300."
        else:
            data = pd.DataFrame([row])[list(model.feature_names_in_)]
            label = int(model.predict(data)[0])
            share = model.predict_proba(data)[0][list(model.classes_).index(label)]
            # model._fit_X holds the training rows: used to flag unfamiliar inputs
            low, high = model._fit_X.min(axis=0), model._fit_X.max(axis=0)
            point = data.to_numpy()[0]
            result = {
                "placed": label == 1,  # assumes 1 = placed, 0 = not placed
                "votes": round(share * model.n_neighbors),
                "total": model.n_neighbors,
                "outside": bool(((point < low) | (point > high)).any()),
            }

    return render_template("index.html", values=values, result=result, error=error)


if __name__ == "__main__":
    app.run(debug=False)
