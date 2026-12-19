"""Train the diabetes model and save it to backend/model.json.   python3 -m backend.train

1. Set aside every 5th patient of each class as the test set.
2. On the other patients only, choose preprocessing and ridge strength by 10-fold
   cross-validation (lowest log loss), then the decision threshold from the same
   out-of-fold predictions.
3. Fit on all training patients, and score the test set once.
"""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from backend.model import FEATURES, MODEL_PATH, PREPROCESSING, DiabetesModel

DATA = Path(__file__).resolve().parents[1] / "data" / "pima-indians-diabetes.csv"
LAMBDAS = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0]
TARGET_SENSITIVITY = 0.80      # screening: find at least 80% of the training patients with diabetes



SCHEMA = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
          "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
HASH = "c1e0f7d59d2e366cff1ab9fee1796e1e381ea5da64c6d96ef4baabf1eda5f238"


def load_data():
    if sha256(DATA.read_bytes()).hexdigest() != HASH:
        raise ValueError("unexpected dataset fingerprint")
    D = np.loadtxt(DATA, delimiter=",")
    if D.shape != (768, 9) or not np.isfinite(D).all() or (D < 0).any() or not np.isin(D[:, 8], [0, 1]).all():
        raise ValueError("invalid Pima schema")
    return D[:, :8], D[:, 8].astype(int)


def every_kth(y, k):
    """Group 0..k-1 for each patient, dealt out in file order within each class."""
    g = np.empty(len(y), int)
    for c in (0, 1):
        i = np.flatnonzero(y == c)
        g[i] = np.arange(len(i)) % k
    return g


def log_loss(y, p):
    return float(-np.mean(np.where(y == 1, np.log(p), np.log1p(-p))))


def auc(y, p):
    P, N = p[y == 1][:, None], p[y == 0]
    return float((P > N).mean() + 0.5 * (P == N).mean())


def wilson(k, n, z=1.96):
    """95% interval for a proportion k/n."""
    c, h = k + z * z / 2, z * np.sqrt(k * (n - k) / n + z * z / 4)
    return [float((c - h) / (n + z * z)), float((c + h) / (n + z * z))]


def score(y, p, threshold):
    h = p >= threshold
    tp, fn = int((h & (y == 1)).sum()), int((~h & (y == 1)).sum())
    fp, tn = int((h & (y == 0)).sum()), int((~h & (y == 0)).sum())
    return {"threshold": float(threshold), "accuracy": (tp + tn) / len(y), "accuracy_95ci": wilson(tp + tn, len(y)),
            "sensitivity": tp / (tp + fn), "sensitivity_95ci": wilson(tp, tp + fn),
            "specificity": tn / (tn + fp), "precision": tp / (tp + fp) if tp + fp else None,
            "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def out_of_fold(R, y, preprocessing, lam, folds):
    """Each patient is predicted by a model that never saw them, preprocessing included."""
    p = np.empty(len(y))
    for f in range(folds.max() + 1):
        held = folds == f
        p[held] = DiabetesModel(preprocessing, lam).fit(R[~held], y[~held]).predict_proba(R[held])
    return p


def train():
    R, y = load_data()
    test = every_kth(y, 5) == 4
    Rt, yt = R[~test], y[~test]

    folds = every_kth(yt, 10)
    search = []
    for prep in PREPROCESSING:
        for lam in LAMBDAS:
            p = out_of_fold(Rt, yt, prep, lam, folds)
            search.append({"preprocessing": prep, "lam": lam, "cv_log_loss": log_loss(yt, p), "cv_auc": auc(yt, p)})
    best = min(search, key=lambda s: s["cv_log_loss"])

    p_cv = out_of_fold(Rt, yt, best["preprocessing"], best["lam"], folds)
    # highest threshold that still reaches the target sensitivity
    pos = np.sort(p_cv[yt == 1])[::-1]
    threshold = float(pos[int(np.ceil(TARGET_SENSITIVITY * len(pos))) - 1])

    model = DiabetesModel(best["preprocessing"], best["lam"]).fit(Rt, yt)
    p = model.predict_proba(R[test])
    return {
        "features": FEATURES,
        "model": model.to_dict(),
        "threshold": threshold,
        "data": {"patients": len(y), "train": len(yt), "train_positive": int(yt.sum()),
                 "test": int(test.sum()), "test_positive": int(y[test].sum())},
        "cv": {"log_loss": best["cv_log_loss"], "auc": best["cv_auc"], "at_threshold": score(yt, p_cv, threshold)},
        "test": {"log_loss": log_loss(y[test], p), "auc": auc(y[test], p),
                 "baseline_accuracy": float(1 - y[test].mean()),
                 "at_threshold": score(y[test], p, threshold), "at_half": score(y[test], p, 0.5)},
        "search": search,
    }


def main():
    r = train()
    MODEL_PATH.write_text(json.dumps(r, indent=1) + "\n")
    print("cross-validation on the training patients")
    for s in r["search"]:
        print(f"  {s['preprocessing']:17s} lam={s['lam']:<6g} log loss={s['cv_log_loss']:.5f}  AUC={s['cv_auc']:.4f}")
    m = r["model"]
    print(f"chosen: {m['preprocessing']}, lam={m['lam']:g}; Newton steps: {m['newton_steps']}; threshold {r['threshold']:.4f}")
    print("data:", r["data"])
    t = r["test"]
    print(f"test: AUC={t['auc']:.4f} log loss={t['log_loss']:.4f} baseline accuracy={t['baseline_accuracy']:.4f}")
    for k in ("at_threshold", "at_half"):
        print(f"  {k}:", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in t[k].items() if "ci" not in a})
    print("saved", MODEL_PATH.name)


if __name__ == "__main__":
    main()
