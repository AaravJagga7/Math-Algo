import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from backend.engine import Objective, solve, sigmoid
from backend.train import load_data, every_kth

rng = np.random.default_rng(22)
X = np.c_[np.ones(60), rng.normal(size=(60, 3))]
y = rng.integers(2, size=60)
o = Objective(X, y, .03)


def test_derivatives():
    b = np.arange(4.)
    e = np.eye(4)*1e-5
    np.testing.assert_allclose(o.grad(b), [(o.loss(b+d)-o.loss(b-d))/2e-5 for d in e], atol=1e-9)
    np.testing.assert_allclose(o.hess(b), o.fd(b)[0], atol=1e-9)
    np.testing.assert_allclose(sigmoid(np.array([-1000, 1000])), [0, 1])


@pytest.mark.parametrize("method", ["gd", "backtracking", "fd", "newton", "damped", "irls"])
def test_match(method):
    sk = LogisticRegression(C=1/(60*.03), tol=1e-11).fit(X[:, 1:], y)
    r = solve(o, method, tol=1e-9)
    assert r["status"] == "converged"
    np.testing.assert_allclose(r["beta"], np.r_[sk.intercept_, sk.coef_[0]], atol=1e-6)


def test_failure():
    assert solve(Objective(np.ones((3, 2)), [1, 1, 0]))["status"] == "singular"
    assert solve(o, start=[1e308]*4)["status"] == "nonfinite"
    assert solve(o, cap=0)["status"] == "iteration_limit"
    assert solve(o, "irls", start=[1000, 0, 0, 0])["status"] == "weight_underflow"


def test_training_partition_smoke():
    R, labels = load_data()
    keep = every_kth(labels, 5) != 4
    from backend.model import DiabetesModel
    m = DiabetesModel().fit(R[keep], labels[keep])
    obj = Objective(np.c_[np.ones(keep.sum()), (m._columns(R[keep])-m.mean)/m.sd], labels[keep], .01)
    for method in ["gd", "fd", "newton", "irls"]:
        assert solve(obj, method)["status"] == "converged"


def test_irls_path_and_counts():
    start = [0.1, -.3, .5, -.7]
    exact = solve(o, start=start)
    irls = solve(o, "irls", start=start)
    np.testing.assert_allclose([r["beta"] for r in exact["trace"]],
                               [r["beta"] for r in irls["trace"]], atol=1e-12)
    fd = solve(o, "fd", cap=1)
    assert fd["counts"]["gradient"] == 2+2*len(start)
    assert fd["final"]["asymmetry"] is not None
    assert solve(o, "backtracking", rate=1e8, shrink=.999)["status"] == "line_search_failed"
    with pytest.raises(ValueError):
        Objective(np.array([[1, np.nan]]), [1])
