import numpy as np
from backend.model import FEATURES, CAN_BE_MISSING
from backend.engine import sigmoid
from backend.feature_engineering import SETS, columns
from backend.preprocessing import design


def explain(row, m):
    missing = [j for j in CAN_BE_MISSING if row[j] in (None, 0)]
    r = [0 if v is None else v for v in row]
    x = design([r], m)[0]
    b = np.array(m["beta"])
    eta = float(x @ b)
    prob = float(sigmoid(eta))
    p, g, _, _, i, bmi, _, a = columns([r], m["fill"])[0, :8]
    J = np.eye(13, 8)
    J[8, 1], J[9, 4], J[10, 7] = 2*g, 1/(1+i), 2*a
    J[11, [1, 5]], J[12, [7, 0]] = [bmi, g], [p, a]
    indices = SETS[m["name"]]
    dp = prob*(1-prob)*((b[1:]/m["scale"]) @ J[indices])
    lo, hi = m["bounds"]
    return dict(probability=prob, logit=eta, intercept=b[0],
                terms=[dict(feature=n, value=v, coefficient=c, contribution=v*c,
                            group="interaction" if j >= 11 else "main")
                       for n, v, c, j in zip(m["features"], x[1:], b[1:], indices)],
                sensitivity={n: None if j in missing+[0, 7] else dp[j] for j, n in enumerate(FEATURES)},
                imputed={FEATURES[j]: "missing" if row[j] is None else "zero" for j in missing},
                outside=[n for j, n in enumerate(FEATURES) if j not in missing and not lo[j] <= r[j] <= hi[j]])
