import json
from hashlib import sha256
import numpy as np
from backend.model import FEATURES, CAN_BE_MISSING, LIMITS
from backend.engine import sigmoid
from backend.feature_engineering import indices, columns
from backend.preprocessing import design


def explain(row, m):
    missing = [j for j in CAN_BE_MISSING if row[j] in (None, 0)]
    r = [0 if v is None else v for v in row]
    x = design([r], m)[0]
    b = np.array(m["beta"])
    eta = float(x @ b)
    prob = float(sigmoid(eta))
    raw = columns([r], m["fill"])[0]
    p, g, _, _, i, bmi, _, a = raw[:8]
    J = np.eye(len(raw), 8)
    J[8, 1], J[9, 4], J[10, 7] = 2*g, 1/(1+i), 2*a
    J[11, [1, 5]], J[12, [7, 0]] = [bmi, g], [p, a]
    selected = indices(m["name"])
    dp = prob*sigmoid(-eta)*((b[1:]/m["scale"]) @ J[selected])
    contrasts = {}
    for j in (0, 7):
        key = FEATURES[j]
        delta = 1 if r[j]+1 <= LIMITS[key][1] else -1
        changed = r.copy()
        changed[j] += delta
        new = float(sigmoid(design([changed], m)[0] @ b))
        contrasts[key] = dict(change=delta, probability=new, difference=new-prob)
    identifier = sha256(json.dumps(m, sort_keys=True, allow_nan=False).encode()).hexdigest()
    cutoff = m.get("threshold", .5)
    lo, hi = m["bounds"]
    return dict(version=2, model_id=m["name"]+"-"+identifier, original=list(row),
                input_order=FEATURES, measurements=dict(zip(FEATURES, raw[:8].tolist())),
                imputed_values={FEATURES[j]:raw[j] for j in missing}, imputation=m["impute"],
                contrasts=contrasts, threshold=cutoff, classification=int(prob >= cutoff),
                probability=prob, logit=eta, intercept=b[0],
                terms=[dict(feature=n, value=v, coefficient=c, contribution=v*c,
                            transformed=raw[j], center=m["mean"][k], scale=m["scale"][k],
                            group="indicator" if j>=13 else "interaction" if j>=11 else "main")
                       for k, (n, v, c, j) in enumerate(zip(m["features"], x[1:], b[1:], selected))],
                sensitivity={n: None if j in missing+[0, 7] else dp[j] for j, n in enumerate(FEATURES)},
                imputed={FEATURES[j]: "missing" if row[j] is None else "zero" for j in missing},
                outside=[n for j, n in enumerate(FEATURES) if j not in missing and not lo[j] <= r[j] <= hi[j]])
