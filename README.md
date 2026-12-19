# Curvance

Local academic demonstration of logistic regression. Use synthetic examples for UI checks. No clinical use. Curvance starts without assessed artifacts. The existing lesson and saved backend model remain accessible at `/?lesson`.

## Local verification

From the repository root, using Python 3.12, uv and Node 24 on Windows PowerShell, in separate terminals

```powershell
if (!(Test-Path .venv)) { uv venv .venv --python 3.12 }
uv pip install -r backend/requirements.txt
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --port 8765
```

```powershell
cd frontend
npm.cmd ci --no-audit --no-fund
npm.cmd test
npm.cmd run build
node smoke.mjs
npm.cmd run dev
```

Open http://localhost:5180/ and http://127.0.0.1:8765/docs. The smoke script starts and closes its own preview server on an available loopback port. Set CHROME to the Chrome executable path if it differs from the Windows default. Activate the virtual environment for the shorter Python commands below. The backend uses NumPy and FastAPI. Scikit-learn is used in verification only.

After building, run `python -m backend.smoke` from the root with the environment active. This check uses disposable synthetic fixtures, isolated local ports and a temporary Chrome profile. It exercises loading, populated, stale and missing model states.

## Source layout

The numerical engine lives in backend/mathematics and backend/optimizers. The public backend.pipeline imports connect feature_engineering, preprocessing, model_selection, evaluation and explainability. backend/api serves the application and backend/experiments owns the local runner. Use `python -m scripts.research --help` to inspect the CLI. The backend.research and backend.smoke commands still work.

frontend/src/Studio.jsx connects pages, components, services and styles. The original lesson stays alongside them. Python checks live in tests, local outputs in artifacts and team documents in docs.

## Data and model contracts

The headerless CSV is byte-checked against SHA-256 `c1e0f7d59d2e366cff1ab9fee1796e1e381ea5da64c6d96ef4baabf1eda5f238`. Preserve CRLF. Input order follows backend.train.SCHEMA. Curvance keeps every fifth record within each class as holdout and repeats that deterministic allocation into five folds on the remaining rows. File order fixes both assignments. Seed 42 controls randomized operations.

Training folds supply medians, ranges, means and population standard deviations. Zero denotes missing glucose, blood pressure, skin thickness, insulin and BMI. Zero pregnancies remains valid. See /api/health for units and accepted input bounds. Prediction requests never write patient data. Local derivatives are per original unit. Missing inputs have no derivative. Pregnancies and age use a one-unit change, reversed at the upper bound. The existing holdout has previously been inspected. Keep its results out of all model and threshold choices. It cannot provide independent external validation.

M0 uses original units. M1 standardizes the eight features. M2 appends glucose squared, log1p insulin and age squared. M3 appends glucose times BMI and age times pregnancies. M4 appends both groups in order. M5 is a proposed fixed subset of pregnancies, glucose, BMI, pedigree, age and glucose times BMI with positive L2. Products and powers use raw imputed units before standardization. Review the subset before running. Within 0.0001 of the lowest pooled out-of-fold log loss, prefer fewer columns, earlier model number, then lower loss. Classification uses 0.5.

The shared float64 engine uses mean negative log likelihood plus lambda/2 times squared slopes. Legacy backend training divides the sum-loss penalty by training row count. Root logreg.py retains its historical sum loss and intercept penalty through compatibility adapters. Curvance uses zero starts, infinity gradient tolerance 1e-6, cap 10000, GD rate 1, FD relative step 1e-5 and optional Armijo backtracking with factor 0.5 and constant 1e-4. IRLS stops explicitly on weight underflow. Solver convergence alone cannot establish a finite optimum under separation.

## Team-owned research workflow

Review EXPERIMENT_PROTOCOL.md and lock the protocol before execution. The following PowerShell command runs the complete suite with the same environment as the backend. Run from the repository root. The suite generates EDA, E01–E11 and finally E12 using the model saved by E08. EDA is descriptive only and never read by model selection.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m scripts.research all --resume --repeats 10
```

Each output is published from a complete temporary file using a hard link on the local filesystem. Use an NTFS workspace. A crash may leave a .partial file. The interrupted experiment restarts from its beginning. The full suite may take considerable time, particularly FD scaling. No training occurs at startup.

The application and runner require schema 3, the expected dataset hash, current Python source fingerprint under backend and scripts, seed, objective and solver settings. E12 additionally requires an exact match with the current E08 model. Incompatible artifacts remain on disk. The API returns 409 and shows a reason in the experiment list. Reload the application after regenerating artifacts.

Resume checks existing jobs before starting new ones. For timing runs it compares Python and NumPy versions, OS, processor, NumPy build configuration, thread environment variables and repetitions. Keep the same physical hardware and workload. Restore the recorded configuration to resume. For an intentional fresh run, substitute `--archive` for `--resume`. This moves prior outputs to a timestamped artifacts/archive directory. Archiving E08 also moves E12. Without either flag existing outputs are protected.

For a staged review, run individual jobs with the environment activated

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m scripts.research EDA
python -m scripts.research E01 --repeats 10
python -m scripts.research E08
# Only after reviewing and locking E08
python -m scripts.research E12
```

Use the same command with E02 through E07, E09, E10 or E11 for the other protocols. E01 and E02 use M1 with lambda 0.01 and training fold zero for validation. Timed cases include warmup and repeated untraced solves. Elapsed time per accepted step divides total solver time by accepted iterations. Traces, curvature and single-step tracemalloc peaks are separate runs. Traced allocation peaks may omit native BLAS workspace and exclude the input arrays. E12 stores fixed-model test resamples and calibration bin components. They exclude refitting uncertainty.

## Inspecting the application

- Reload after generation. GET /api/health distinguishes API availability from E08 readiness. GET /api/experiments lists states. GET /api/views/{key} returns display data. GET /api/artifacts/{key} serves validated, allowlisted JSON up to 128 MiB per file. Files are parsed locally, so peak memory can exceed their on-disk size. GET /api/configuration/{key} returns saved experiment metadata. Missing files return 404 and invalid files return 409. Keep the artifacts folder trusted.
- GET /api/training loads E08. POST /api/studio/predict and /api/sensitivity accept the same eight inputs as the legacy example below. Response version 2 includes an ordered input vector, imputation values, model fingerprint, term calculations, probability, decision and local changes. Inspect the typed schema in /docs. Only the original lesson uses /api/model and /api/predict.
- GET /api/evaluation and /api/views/E12 check the E08 model before returning evaluation. The latter includes tie-aware curves, bin counts, errors and a development-prevalence baseline. The saved artifact contains sorted labels, probabilities and logits for reproducibility without patient measurements. AUC uses logits to avoid sigmoid saturation ties. Uncertainty from the fixed-model bootstrap excludes model selection and refitting. No clinical or causal inference is supported.
- backend/experiments/eda.py produces separate development and full summaries using 12 common histogram bins per feature across classes. Statistics exclude unmeasured entries. Association matrices use pairwise observed rows, tied average ranks and sample covariance. VIF uses median-filled columns and returns null for constant or numerically redundant terms. Outlier counts use 1.5 interquartile ranges. Duplicates remain in the data.
- E11 uses identical folds and penalty 0.01 for the recorded, mean, median, five-indicator and three ablation variants. These diagnostic comparisons do not expand the E08 selection grid. E09 displays paths for the fixed M1 representation.
- The solver records termination and work counts. Rank checks and the FD positive-definiteness guard are part of solver time. A singular, indefinite or non-descent step stops the affected method. Only explicitly damped methods retry rejected steps. A separating coefficient vector invalidates a small-gradient convergence claim for unregularized fits. This witness check cannot exclude every form of quasi-separation. backend/experiments/inspection.py replays first, middle and final states on a separate objective for designs with at most 33 parameters. Large designs retain final curvature. Step diagnostics use the accepted correction and step size.
- backend/experiments/timing.py summarizes successful samples with quartiles and median. E03 varies predictor count d, E04 varies rows n. The parameter count is d + 1. Each valid size contributes one median to an unweighted base-10 log-log fit. The plot uses isolated measurements and dashed fits over the measured range. Fits require five distinct valid sizes and a converged trace. Constant timings have undefined R². Total runtime includes iteration count. Per-step time averages over accepted iterations. Inspect failures and sample counts alongside the estimates.
- E09 uses fixed M1 terms across penalties. Failed fits break the path. E11 compares one named coefficient at a time across variants at fixed λ. An excluded predictor has no coefficient. A measured zero remains zero. E08 compares parameter counts and median training-fold Hessian condition at each candidate's fitted coefficients. Undefined conditions remain visible. Only development loss and the documented tie rule determine selection.
- Compare objective gaps only within a shared case. Each gap is measured from the lowest successful final loss. A single successful solution has no comparator. Gradient tolerance alone cannot establish the existence of a finite solution under separation.

Overview separates the analytic landscape demonstration from recorded results. Prediction sends the eight inputs to the validated studio endpoint. Dataset separates development and full-population summaries. Optimization groups trajectories, curvature, scaling and numerical stability. Model Evaluation separates development selection from reserved outcomes, calibration and robustness.

To refresh the ten desktop and mobile previews, build the frontend and run the following from the root. This writes labeled synthetic previews in `screenshots/` and checks all twelve investigations and EDA in a temporary workspace.

```powershell
$env:CURVANCE_SCREENSHOTS = "1"
.\.venv\Scripts\python.exe -m backend.smoke
Remove-Item Env:CURVANCE_SCREENSHOTS
```

The team reviews code, runs assessed experiments, computes timing summaries and log-log slopes, and prepares its own plots, tables, derivations, interpretations, report, presentation and required AI-use record. The sections below document the original project. The original training command overwrites backend/model.json and is unnecessary for Curvance.

# Original lesson documentation

- `REPORT.md`: the maths, the experiments and their results (`logreg.py`, `experiments.py`)
- `backend/`: trains the prediction model and serves it through an API
- `frontend/`: interactive React site, live at https://newton-diabetes-lesson.vercel.app

## Run it

From this folder:

```
python3 -m pip install -r backend/requirements.txt
python3 -m backend.train                            # trains, writes backend/model.json
python3 -m uvicorn backend.app:app --port 8765      # API, docs at http://localhost:8765/docs
python3 -m pytest tests                             # tests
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
