"""Compatibility, timing and feature-family regression tests on small synthetic data."""
import json

import numpy as np
import pytest

from backend.experiments import runner, timing
from backend.feature_engineering import ABLATIONS, SETS, columns
from backend.model_selection import candidate
from backend.pipeline import design, explain, prepare
from backend.train import every_kth
from scripts.research import execute
from tests.test_backend import PATIENT, client
from tests.test_pipeline import R, y


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "HASH", "test-only")
    monkeypatch.setattr(runner, "load_data", lambda: (R, y))
    return tmp_path


@pytest.mark.parametrize("field,value,message", [
    ("version", -1, "Incompatible artifact schema"),
    ("hash", "changed", "Stale artifact"),
    ("code", "changed", "Stale artifact"),
    ("seed", -1, "Incompatible configuration"),
])
def test_stale_model(local, field, value, message):
    execute("E08")
    data = runner.read("E08")
    data[field] = value
    path = local / "E08.json"
    path.write_text(json.dumps(data), encoding="utf8")
    original = path.read_bytes()
    assert message in client.get("/api/experiments").json()["E08"]
    assert not client.get("/api/health").json()["model_ready"]
    assert client.post("/api/studio/predict", json=PATIENT).status_code == 409
    for url in ("training", "views/E08", "configuration/E08", "artifacts/E08"):
        assert client.get("/api/"+url).status_code == 409
    with pytest.raises(runner.CompatibilityError):
        execute("E08", resume=True)
    assert original == path.read_bytes()


def test_evaluation_mismatch_everywhere(local):
    execute("E08")
    execute("E12")
    data = runner.read("E12")
    data["result"]["model"]["beta"][0] += .1
    (local/"E12.json").write_text(json.dumps(data))
    assert "Incompatible E12" in client.get("/api/experiments").json()["E12"]
    assert client.get("/api/health").json()["model_ready"]
    for url in ("evaluation","views/E12","configuration/E12","artifacts/E12"):
        assert client.get("/api/"+url).status_code == 409
    with pytest.raises(runner.CompatibilityError):
        execute("E12", resume=True)


def test_resume_preflight(local, monkeypatch):
    execute("E01", repeats=1)
    original = (local/"E01.json").read_bytes()
    monkeypatch.setenv("OPENBLAS_NUM_THREADS","999")
    with pytest.raises(runner.CompatibilityError) as err:
        execute("all", repeats=2, resume=True)
    assert "OPENBLAS_NUM_THREADS" in str(err.value) and "repetitions" in str(err.value)
    assert not (local/"EDA.json").exists()
    assert original == (local/"E01.json").read_bytes()


def test_scaling_stats_and_missing_sizes():
    cases = []
    for n in range(1,7):
        samples = [dict(seconds=n*n*.1*k, per_step=None, status="converged") for k in (.5,1,1.5)]
        samples.append(dict(status="singular"))
        stats = timing.summarize(samples)
        cases.append(dict(n=n, runs=[dict(method="gd", status="converged", timing=stats)]))
        assert stats["seconds"]["q1"] < stats["seconds"]["median"] < stats["seconds"]["q3"]
    cases[0]["runs"][0]["status"] = "singular"
    total, per_step = timing.scaling(cases,"n")
    assert total["valid_sizes"] == 5 and total["measurements"] == 15
    assert total["failed_samples"] == 6
    np.testing.assert_allclose([total[k] for k in ("intercept","slope","r_squared")],[-1,2,1])
    assert timing.matches([{**total,"slope":total["slope"]+1e-14}],[total])
    assert not timing.matches([{**total,"slope":total["slope"]+.1}],[total])
    assert not timing.matches([{**total,"measurements":16}],[total])
    assert per_step["slope"] is None and per_step["status"]=="insufficient measurements"
    assert timing.scaling(cases[:-1],"n")[0]["slope"] is None
    for case in cases:
        case["runs"][0]["timing"]["seconds"]["median"] = 1
    assert timing.scaling(cases,"n")[0]["r_squared"] is None


@pytest.mark.parametrize("name", [*SETS, *ABLATIONS])
def test_family_conditioning_and_sensitivities(name):
    folds = every_kth(y, 5)
    cv = candidate(R,y,folds,name,.01)
    assert cv["status"] == "converged"
    assert cv["parameters"] == len(cv["features"])+1
    assert cv["median_condition"] == pytest.approx(np.median(cv["fold_conditions"]))
    m = prepare(R[folds!=0], name)
    m["beta"] = np.linspace(-.02,.02,cv["parameters"]).tolist()
    row = R[1]
    result = explain(row,m)
    assert result["logit"] == pytest.approx((design([row],m)@m["beta"])[0])
    for j,feature in enumerate(result["input_order"][1:7],1):
        delta = np.eye(8)[j]*1e-5
        change = explain(row+delta,m)["probability"]-explain(row-delta,m)["probability"]
        assert result["sensitivity"][feature] == pytest.approx(change/2e-5,abs=1e-8)


def test_feature_definitions_and_missingness():
    row = np.array([[0,2,0,4,5,6,7,8]])
    actual = columns(row, [10,11,12,13,14])[0]
    np.testing.assert_allclose(actual,[0,2,11,4,5,6,7,8,4,np.log1p(5),64,12,0,0,1,0,0,0])


@pytest.mark.parametrize("key", ["E09", "E11"])
def test_incomplete_or_inconsistent_coefficient_series(local,key):
    execute(key)
    path = local/(key+".json")
    data = runner.read(key)
    removed = data["result"].pop()
    path.write_text(json.dumps(data))
    assert client.get("/api/views/"+key).status_code == 409
    data["result"].append(removed)
    removed["fit"]["beta"][1] += 1
    path.write_text(json.dumps(data))
    assert client.get("/api/views/"+key).status_code == 409
