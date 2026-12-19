import numpy as np
from backend.engine import sigmoid
from backend.train import auc, score


def metrics(y, z):
    y, z = np.asarray(y, float), np.asarray(z, float)
    if (y.ndim != 1 or y.shape != z.shape or not np.isfinite(z).all()
            or not np.array_equal(np.unique(y), [0., 1.])):
        raise ValueError("evaluation requires both binary classes and matching finite logits")
    p = sigmoid(z)
    s = score(y, p, .5)
    # Ranking logits avoids artificial ties when sigmoid rounds to exactly 1.
    return dict(s, recall=s["sensitivity"], balanced_accuracy=(s["sensitivity"]+s["specificity"])/2,
                f1=2*s["tp"]/(2*s["tp"]+s["fp"]+s["fn"]), auc=auc(y, z),
                brier=float(np.mean((p-y)**2)), log_loss=float(np.logaddexp(0, (1-2*y)*z).mean()))


def evaluation(y, z, training_rate):
    order = np.argsort(-z)
    labels, scores = y[order], z[order]
    ends = np.r_[np.diff(scores)!=0, True]
    tp = np.cumsum(labels)[ends]
    fp = np.cumsum(1-labels)[ends]
    recall = tp/tp[-1]
    p = sigmoid(scores)
    edges = np.linspace(0, 1, 11)
    baseline = np.full(len(y), np.log(training_rate/(1-training_rate)))
    return dict(labels=labels.tolist(), probabilities=p.tolist(), logits=scores.tolist(),
                roc=[[0,0]]+np.c_[fp/fp[-1], recall].tolist(),
                pr=[[0,1]]+np.c_[recall, tp/(tp+fp)].tolist(),
                baseline=metrics(y, baseline), training_rate=float(training_rate),
                errors=dict(edges=edges.tolist(), **{
                    key:np.histogram(p[mask], edges)[0].tolist() for key, mask in
                    (("fp",(labels==0)&(p>=.5)), ("fn",(labels==1)&(p<.5)))}))
