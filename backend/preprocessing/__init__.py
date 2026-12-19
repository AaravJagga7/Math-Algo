import numpy as np
from backend.model import CAN_BE_MISSING
from backend.feature_engineering import NAMES, indices, columns


def prepare(R, name, impute="median"):
    raw = R[:, CAN_BE_MISSING]
    if impute == "recorded":
        fill = np.zeros(len(CAN_BE_MISSING))
    else:
        reducer = {"median": np.nanmedian, "mean": np.nanmean}[impute]
        fill = reducer(np.where(raw == 0, np.nan, raw), axis=0)
    if not np.isfinite(fill).all():
        raise ValueError("empty training feature")
    A = columns(R, fill)
    B = A[:, indices(name)]
    mu, sd = B.mean(0), B.std(0)
    if name == "M0":
        mu.fill(0)
        sd.fill(1)
    sd[sd == 0] = 1.
    return dict(name=name, features=[NAMES[i] for i in indices(name)], impute=impute,
                fill=fill.tolist(), mean=mu.tolist(), scale=sd.tolist(),
                bounds=[A[:, :8].min(0).tolist(), A[:, :8].max(0).tolist()])


def design(R, m):
    B = columns(R, m["fill"])[:, indices(m["name"])]
    return np.c_[np.ones(len(R)), (B-m["mean"])/m["scale"]]
