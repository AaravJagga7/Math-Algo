import json
import pytest
from backend.experiments import runner as research
from tests.test_backend import client, PATIENT
from tests.test_pipeline import R, y
from backend.pipeline import select


def test_empty_and_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "ROOT", tmp_path)
    assert client.get("/api/health").json()["rows"] == 768
    assert client.get("/api/training").status_code == 404
    assert client.post("/api/sensitivity", json=PATIENT).status_code == 404
    assert client.get("/api/artifacts/foo").status_code == 404
    path = tmp_path / "E08.json"
    path.write_text('{"result":NaN}')
    assert client.get("/api/experiments").json()["E08"] == "Invalid artifact"
    result = select(R, y)
    m = result["model"]
    obj = research.Objective(research.design(R, m), y, m["lam"])
    result.update(curvature=research.curvature(obj, m["beta"]),
                  landscape=research.slice_loss(obj, m["beta"]))
    metadata = dict(hash=research.HASH, id="E08", version=research.VERSION,
                    code=research.fingerprint(), seed=research.SEED, objective=research.OBJECTIVE,
                    tolerance=1e-6, cap=10000, gradient_norm="infinity", armijo=1e-4, shrink=.5)
    path.write_text(json.dumps(dict(metadata, result=result)))
    assert client.get("/api/training").status_code == 200
    assert client.post("/api/sensitivity", json=PATIENT).json()["imputed"]["insulin"] == "missing"
    assert client.post("/api/studio/predict", json=dict(PATIENT, age=True)).status_code == 422
    assert client.post("/api/studio/predict", content=json.dumps(dict(PATIENT, age=float("inf"))),
                       headers={"content-type":"application/json"}).status_code == 422
    result["curvature"]["matrix"] = [[1]]
    path.write_text(json.dumps(dict(metadata, result=result)))
    assert client.get("/api/training").status_code == 409


def test_benchmark():
    cases = research.benchmark(*research.synthetic(30, 3), .01, research.METHODS, 2)
    assert all(len(r["samples"]) == 2 for r in cases["runs"])
    json.dumps(cases, allow_nan=False)


def test_local_workflow(tmp_path, monkeypatch):
    """Exercise dispatch with tiny fixtures, never the assessed benchmark sizes."""
    monkeypatch.setattr(research, "ROOT", tmp_path)
    monkeypatch.setattr(research, "load_data", lambda: (R, y))
    monkeypatch.setattr(research, "HASH", "test-fixture")
    synthetic, solve = research.synthetic, research.solve
    monkeypatch.setattr(research, "synthetic", lambda n, d, *a, **kw: synthetic(35, 3, *a, **kw))

    def short(obj, method, **kwargs):
        kwargs.setdefault("cap", 3)
        return solve(obj, method, **kwargs)

    monkeypatch.setattr(research, "solve", short)
    with pytest.raises(FileNotFoundError):
        research.generate("E12", 1)
    for key in research.IDS:
        research.generate(key, 1)
        assert research.read(key)["hash"] == "test-fixture"
    with pytest.raises(FileExistsError):
        research.generate("E08", 1)
    assert client.get("/api/experiments").json()["E01"] == "Contains failures"
    assert client.get("/api/artifacts/E12").status_code == 200
    config = client.get("/api/configuration/E08").json()
    assert config["seed"] == research.SEED and "result" not in config
    assert client.get("/api/configuration/unknown").status_code == 404
    assert client.get("/api/evaluation").status_code == 200
    held = research.read("E12")
    held["result"]["model"]["beta"][0] += .1
    (tmp_path / "E12.json").write_text(json.dumps(held))
    assert client.get("/api/evaluation").status_code == 409
