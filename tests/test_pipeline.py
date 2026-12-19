import json
import numpy as np
import pytest
from backend.pipeline import prepare, design, explain, select, curvature, slice_loss, SETS
from backend.engine import Objective

rng = np.random.default_rng(77)
R = rng.uniform(1, 10, (100, 8))
R[0, 1:6] = 0
y = rng.integers(2, size=100)


def test_saturated_logits_keep_rank():
    from backend.evaluation import metrics
    assert metrics([0, 1], [80., 90.])["auc"] == 1.
    assert metrics([1, 0], [80., 90.])["auc"] == 0.
    with pytest.raises(ValueError):
        metrics([0, 1], [np.inf, 90.])


def test_tiny_and_zero_curvature_serialize():
    obj = Objective(np.ones((2, 1)), [0, 1])
    tiny = curvature(obj, [500.])
    assert tiny["matrix"][0][0] > 0 and np.isfinite(tiny["fd_relative"])
    zero = curvature(obj, [1000.])
    assert zero["condition"] is None and zero["fd_relative"] is None
    json.dumps([tiny, zero], allow_nan=False)


def test_invalid_folds_cannot_leave_uninitialized_predictions():
    from backend.model_selection import candidate
    with pytest.raises(ValueError):
        candidate(R, y, np.arange(len(y)) % 6, "M1", .01)


@pytest.mark.parametrize("name", SETS)
def test_chain(name):
    m = prepare(R[:80], name)
    assert m["fill"][0] == np.median(R[1:80, 1])
    m["beta"] = np.linspace(-.01, .01, len(m["features"])+1).tolist()
    row = R[-1]
    a = explain(row, m)
    assert a == explain(row, json.loads(json.dumps(m)))
    assert a["logit"] == pytest.approx(a["intercept"]+sum(t["contribution"] for t in a["terms"]))
    for j, v in enumerate(a["sensitivity"].values()):
        if j in (0, 7):
            assert v is None
            continue
        d = np.eye(8)[j]*1e-5
        assert v == pytest.approx((explain(row+d, m)["probability"]-explain(row-d, m)["probability"])/2e-5, abs=1e-8)
    assert explain(R[0], m)["sensitivity"]["glucose"] is None


def test_selection():
    res = select(R, y)
    m = res["model"]
    assert len(res["search"]) == 35
    o = Objective(design(R, m), y, m["lam"])
    assert curvature(o, m["beta"])["fd_relative"] < 1e-7
    assert slice_loss(o, m["beta"])["loss"][10][10] == pytest.approx(res["fit"]["final"]["loss"])
    json.dumps(res, allow_nan=False)
