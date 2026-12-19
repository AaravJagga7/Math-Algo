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
    return dict(s, f1=2*s["tp"]/(2*s["tp"]+s["fp"]+s["fn"]), auc=auc(y, z),
                brier=float(np.mean((p-y)**2)), log_loss=float(np.logaddexp(0, (1-2*y)*z).mean()))
