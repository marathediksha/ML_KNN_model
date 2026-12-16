import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "knn_model.pkl", "rb") as f:
    model = pickle.load(f)

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Placement predictor</title>
  <style>
:root { --bg:#e9eef6; --card:#fff; --ink:#16233f; --accent:#2f4bb5; --line:#b9c4da; --yes:#d8f0df; --no:#fbe3d6; }
* { box-sizing: border-box; }
body { margin:0; min-height:100vh; display:grid; place-items:center; padding:1rem;
       background:var(--bg); color:var(--ink); font:1rem/1.5 "Segoe UI", system-ui, sans-serif; }
main { width:100%; max-width:52rem; display:grid; grid-template-columns:1fr 1fr; background:var(--card);
       border-top:8px solid var(--accent); border-radius:8px; overflow:hidden; }
header { grid-column:1 / -1; padding:2rem 2rem 1rem; }
h1 { margin:0 0 .5rem; font:700 2.2rem/1.15 Georgia, serif; }
h2 { margin:0; font:700 1.6rem/1.25 Georgia, serif; }
header p { margin:0; max-width:36rem; }
form { display:flex; flex-direction:column; gap:.5rem; padding:1rem 2rem 2rem; }
input { font:inherit; padding:.7rem; border:1px solid var(--line); border-radius:4px; margin-bottom:.75rem; }
button { font:inherit; font-weight:600; padding:.8rem; border:0; border-radius:4px; background:var(--accent); color:#fff; cursor:pointer; }
input:focus-visible, button:focus-visible { outline:3px solid #f2a93b; outline-offset:2px; }
.result { margin:1rem 2rem 2rem 0; padding:1.5rem; border:1px dashed var(--line); border-radius:6px;
          display:flex; flex-direction:column; justify-content:center; text-align:center; }
.yes { background:var(--yes); border-style:solid; }
.no { background:var(--no); border-style:solid; }
@media (max-width:640px) { main { grid-template-columns:1fr; } .result { margin:0 2rem 2rem; } }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Placement predictor</h1>
      <p>Enter a student’s CGPA and IQ. The model compares them with the most similar students it learned from.</p>
    </header>

    <form method="post">
      <label for="cgpa">CGPA (0 to 10)</label>
      <input id="cgpa" name="cgpa" type="number" min="0" max="10" step="any" required value="{{ values.get('cgpa', '') }}">

      <label for="iq">IQ (1 to 300)</label>
      <input id="iq" name="iq" type="number" min="1" max="300" step="any" required value="{{ values.get('iq', '') }}">

      <button type="submit">Predict placement</button>
    </form>

    <section class="result {% if result %}{{ 'yes' if result.placed else 'no' }}{% endif %}" aria-live="polite">
      {% if error %}
        <p>{{ error }}</p>
      {% elif result %}
        <h2>{{ 'Likely to be placed' if result.placed else 'Unlikely to be placed' }}</h2>
        <p>{{ result.votes }} of the {{ result.total }} most similar students had this outcome.</p>
        {% if result.outside %}<p>These values are outside the training data, so treat this result with caution.</p>{% endif %}
      {% else %}
        <p>Your prediction will appear here.</p>
      {% endif %}
    </section>
  </main>
</body>
</html>
"""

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

    return render_template_string(PAGE, values=values, result=result, error=error)


if __name__ == "__main__":
    app.run(debug=False)
