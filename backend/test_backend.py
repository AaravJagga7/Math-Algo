import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from backend import predict
from backend.app import app
from backend.model import MODEL_PATH, load
from backend.train import every_kth, load_data, train

client = TestClient(app)
PATIENT = {"pregnancies": 6, "glucose": 148, "blood_pressure": 72, "skin_thickness": 35,
           "insulin": None, "bmi": 33.6, "pedigree": 0.627, "age": 50}


def training_rows():
    R, y = load_data()
    keep = every_kth(y, 5) != 4
    return R[keep], y[keep]


def test_saved_model_is_what_training_produces():
    def check(a, b):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            [check(a[k], b[k]) for k in a]
        elif isinstance(a, list):
            assert len(a) == len(b)
            [check(u, v) for u, v in zip(a, b)]
        else:
            assert a == (b if isinstance(b, str) or b is None else pytest.approx(b, rel=1e-8, abs=1e-10))
    check(train(), json.loads(MODEL_PATH.read_text()))


def test_coefficients_match_scikit_learn():
    R, y = training_rows()
    m, _ = load()
    X = (m._columns(R) - m.mean) / m.sd
    sk = LogisticRegression(C=1 / m.lam, tol=1e-10, max_iter=10000).fit(X, y)
    np.testing.assert_allclose(m.coef, np.r_[sk.intercept_, sk.coef_[0]], atol=1e-5)


def test_api_agrees_with_model_and_parts_add_up():
    r = client.post("/api/predict", json=PATIENT).json()
    m, rec = load()
    assert r["probability"] == pytest.approx(m.predict_proba([[6, 148, 72, 35, 0, 33.6, 0.627, 50]])[0])
    eta = r["intercept"] + sum(r["contributions"].values())
    assert r["probability"] == pytest.approx(1 / (1 + np.exp(-eta)))
    assert r["flagged"] == (r["probability"] >= rec["threshold"])


def test_null_and_zero_both_mean_missing():
    a = client.post("/api/predict", json={**PATIENT, "insulin": 0}).json()
    assert a == client.post("/api/predict", json=PATIENT).json()


@pytest.mark.parametrize("change", [{"age": 5}, {"glucose": -1}, {"bmi": "x"}, {"pregnancies": None}, {"typo": 1}])
def test_bad_input_is_rejected(change):
    assert client.post("/api/predict", json={**PATIENT, **change}).status_code == 422


def test_model_endpoint():
    assert client.get("/api/model").json()["data"]["patients"] == 768


def test_typed_values_give_the_same_answer_as_the_api(monkeypatch, capsys):
    typed = iter(["6", "abc", "9999", "148", "72", "35", "", "33.6", "0.627", "5", "50"])   # with mistakes
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    predict.main()
    out = capsys.readouterr().out
    assert f"{client.post('/api/predict', json=PATIENT).json()['probability']:.1%}" in out
    assert "Higher risk" in out and "median was used: insulin" in out
