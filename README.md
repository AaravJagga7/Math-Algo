# Predicting diabetes with logistic regression trained by Newton's method

- `REPORT.md`: the maths, the experiments and their results (`logreg.py`, `experiments.py`)
- `backend/`: trains the prediction model and serves it through an API
- `frontend/`: interactive React site, live at https://newton-diabetes-lesson.vercel.app

## Run it

From this folder:

```
python3 -m pip install -r backend/requirements.txt
python3 -m backend.train                            # trains, writes backend/model.json
python3 -m uvicorn backend.app:app --port 8765      # API, docs at http://localhost:8765/docs
python3 -m pytest backend                           # tests
```

To type in your own values and get an answer in the terminal:

```
python3 -m backend.predict
```

For the website, in a second terminal:

```
cd frontend
npm install
npm run dev                                         # http://localhost:5180
```

The site loads the trained model from the backend (`/api/model`) and evaluates it in the browser, so the bubbles and sliders respond instantly. Without it, the model is trained in the browser instead.

## Publish

The live site runs the same backend as a Vercel Python function (`api/index.py`, set up in `vercel.json`). From this folder:

```
npx vercel link --yes --project newton-diabetes-lesson   # first time only
npx vercel deploy --prod
```

Retrain with `python3 -m backend.train` first if the training code changed: the site serves the saved `backend/model.json`.

## How the backend model is trained

1. Every 5th patient of each class is set aside: 153 test patients, 615 for training. The split is by file order, so it is the same every time.
2. On the training patients only, 10-fold cross-validation compares three ways of handling missing values and seven ridge strengths. The lowest log loss wins: missing values replaced by the training median, λ = 3.
3. The cut-off (28.9%) is the highest one that finds at least 80% of the training patients with diabetes in cross-validation.
4. Newton's method fits the final model in 5 steps. The test patients are then scored once. The tests check the coefficients against scikit-learn.

| 153 test patients | cut-off 28.9% | cut-off 50% |
|---|---|---|
| Accuracy | 70.6% | 74.5% |
| Diabetes cases found | 42 of 53 | 30 of 53 |
| False alarms | 34 of 100 | 16 of 100 |

ROC AUC is 0.814. Always answering "no diabetes" would be 65.4% accurate. With only 153 test patients, these figures are uncertain by several points; `backend/model.json` has 95% intervals.

The 77.9% accuracy in `REPORT.md` is a different measurement: 10-fold cross-validation over all 768 patients, using the values as recorded and a 50% cut-off.

## API

`POST /api/predict` (use `null` for a measurement that was not taken):

```
curl -X POST localhost:8765/api/predict -H 'Content-Type: application/json' -d '{"pregnancies": 6, "glucose": 148, "blood_pressure": 72, "skin_thickness": 35, "insulin": null, "bmi": 33.6, "pedigree": 0.627, "age": 50}'
```

`GET /api/model` returns the coefficients, the cross-validation search and the test results.

The data covers women of Pima heritage aged 21 or over. This is a classroom model, not medical advice.
