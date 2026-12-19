"""Verification with small fixtures. No assessed experiment output."""
import json
import numpy as np
import pytest
from backend.engine import Objective, sigmoid, solve
from backend.experiments import runner, eda, timing
from backend.experiments.inspection import checkpoints
from backend.evaluation import metrics, evaluation
from backend.pipeline import explain, prepare, design
from backend.model_selection import candidate
from backend.train import every_kth
from tests.test_backend import client
from tests.test_pipeline import R, y
from scripts.research import execute


def example(lam=.01):
    return Objective(*runner.synthetic(60,4),lam)


@pytest.mark.parametrize("method",["newton","fd","irls","gd","backtracking","damped"])
def test_separation(method):
    obj=Objective(np.array([[1.,-1],[1,1]]),[0,1])
    result=solve(obj,method,tol=.001)
    assert result["status"]=="separated"
    assert solve(Objective(obj.X,obj.y,.1),method)["status"]=="converged"


def test_failed_iteration_consistency(monkeypatch):
    obj=example()
    monkeypatch.setattr(obj,"fd",lambda b,h:(np.diag([-1.,1,1,1,1]),.3))
    r=solve(obj,"fd")
    assert r["status"]=="indefinite" and r["final"]["iteration"]==0
    monkeypatch.setattr(obj,"irls",lambda b: obj.grad(b))
    assert solve(obj,"irls")["status"]=="non_descent"
    r=solve(obj,"backtracking",rate=1e8,shrink=.999)
    assert r["status"]=="line_search_failed"
    assert r["counts"]["rejected"]==60 and r["counts"]["loss"]==61
    assert r["trace"][-1]["beta"]==r["beta"]
    assert obj.loss(np.array(r["beta"]))==r["final"]["loss"]


def test_replay_and_armijo():
    obj=example()
    run=solve(obj,"backtracking",rate=50)
    saved=obj.count.copy()
    inspected=checkpoints(obj,run)
    assert obj.count==saved
    for p in inspected:
        b=np.array(p["beta"])
        np.testing.assert_allclose(p["gradient"],obj.grad(b))
        if "direction" in p:
            assert p["actual"]>=-1e-4*(obj.grad(b)@p["correction"])-1e-14
    for method in ("newton","fd","irls"):
        run=solve(obj,method)
        assert checkpoints(obj,run)[0]["residual"]<1e-9


def test_objective_stencil_and_penalty():
    obj=example()
    b=np.arange(5)/8
    e=np.eye(5)*.0002
    H=np.array([[(obj.loss(b+i+j)-obj.loss(b+i-j)-obj.loss(b-i+j)+obj.loss(b-i-j))/1.6e-7
                 for i in e] for j in e])
    np.testing.assert_allclose(obj.hess(b),H,atol=1e-7)
    np.testing.assert_allclose(obj.hess(b)-example(0).hess(b),np.diag([0]+[.01]*4),atol=1e-12)


@pytest.mark.parametrize("name",["flags","no_skin","no_insulin","no_both","M4"])
def test_trace(name):
    m=prepare(R,name)
    m.update(beta=solve(Objective(design(R,m),y,.01))["beta"],threshold=.5)
    row=R[0].tolist()
    row[2]=None
    result=explain(row,m)
    assert result["original"]==row and result["version"]==2
    assert list(result["imputed_values"].values())==m["fill"]
    for t in result["terms"]:
        assert t["value"]==pytest.approx((t["transformed"]-t["center"])/t["scale"])
    logit=result["intercept"]+sum(t["contribution"] for t in result["terms"])
    assert result["probability"]==pytest.approx(sigmoid(logit))
    assert result["classification"]==int(result["probability"]>=.5)
    row[0]+=1
    assert result["contrasts"]["pregnancies"]["probability"]==explain(row,m)["probability"]
    json.dumps(result,allow_nan=False)


def test_folds(monkeypatch):
    import backend.model_selection as selection
    folds=every_kth(y,5)
    seen=[]
    def inspect(rows,*args):
        np.testing.assert_array_equal(rows,R[folds!=len(seen)])
        seen.append(len(rows))
        return prepare(rows,*args)
    monkeypatch.setattr(selection,"prepare",inspect)
    candidate(R,y,folds,"flags",.01)
    assert len(seen)==5


def test_eda_duplicate_and_missing():
    raw=R.copy()
    raw[0,0]=0
    a=eda.summarize(np.vstack([raw,raw[0]]),np.r_[y,y[0]])
    assert a["features"][0]["missing"]==0 and a["comissing"][2][3]==2
    assert a["repeated_rows"]==1
    np.testing.assert_allclose(np.diag(a["matrices"]["spearman"]),1)
    json.dumps(a,allow_nan=False)


def test_evaluation():
    z=np.array([-2.,0.,0.,3.])
    labels=np.array([0,0,1,1])
    report=evaluation(labels,z,.4)
    x,t=np.array(report["roc"]).T
    assert np.trapezoid(t,x)==pytest.approx(metrics(labels,z)["auc"])
    assert metrics(report["labels"],report["logits"])==metrics(labels,z)
    assert sum(report["errors"]["fp"])==1


def test_resume_archive_and_malformed(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,"ROOT",tmp_path)
    monkeypatch.setattr(runner,"HASH","test")
    monkeypatch.setattr(runner,"load_data",lambda:(R,y))
    execute("EDA",1)
    path=tmp_path/"EDA.json"
    before=path.read_bytes()
    execute("EDA",1,resume=True)
    assert before==path.read_bytes()
    execute("EDA",1,archive=True)
    assert next(tmp_path.glob("archive/*/EDA.json")).read_bytes()==before
    assert client.get("/api/views/EDA").json()["development"]["rows"]<len(R)
    data=runner.read("EDA")
    data["result"]["full"]["classes"]=[0,0]
    path.write_text(json.dumps(data))
    assert client.get("/api/views/EDA").status_code==409
    with pytest.raises(ValueError):
        execute("EDA",resume=True)


def test_scaling_excludes_failed_samples():
    cases=[]
    for n in range(1,7):
        summary=timing.summarize([dict(seconds=n*n,per_step=n,status="converged"),
                                  dict(seconds=1,per_step=1,status="iteration_limit")])
        assert summary["failures"]==1
        cases.append(dict(n=n,runs=[dict(method="gd",timing=summary,status="converged")]))
    fits=timing.scaling(cases,"n")
    np.testing.assert_allclose([r["slope"] for r in fits],[2,1])


def test_failed_gradient_preserves_last_complete_state(monkeypatch):
    obj=example()
    grad=obj.grad
    def fail_next(b):
        if np.any(b):
            raise FloatingPointError
        return grad(b)
    monkeypatch.setattr(obj,"grad",fail_next)
    result=solve(obj)
    assert result["status"]=="nonfinite"
    assert result["beta"]==result["trace"][0]["beta"]
    assert result["final"]["iteration"]==0


def test_api_version_and_readiness(tmp_path,monkeypatch):
    from tests.test_backend import PATIENT
    monkeypatch.setattr(runner,"ROOT",tmp_path)
    monkeypatch.setattr(runner,"HASH","fixture")
    monkeypatch.setattr(runner,"load_data",lambda:(R,y))
    assert not client.get("/api/health").json()["model_ready"]
    execute("E08",1)
    assert client.get("/api/health").json()["model_ready"]
    result=client.post("/api/studio/predict",json=PATIENT).json()
    assert result["version"]==2 and result["imputed_values"]["insulin"]>0
    assert result["original"][4] is None and result["input_order"][4]=="insulin"
    assert result["intercept"]+sum(t["contribution"] for t in result["terms"])==pytest.approx(result["logit"])
    data=runner.read("E08")
    data["result"]["fit"]["checkpoints"][0]["loss"]+=1
    (tmp_path/"E08.json").write_text(json.dumps(data))
    assert client.post("/api/studio/predict",json=PATIENT).status_code==409
