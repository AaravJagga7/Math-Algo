import numpy as np
from backend.model import FEATURES, CAN_BE_MISSING

NAMES = FEATURES + ["glucose²", "log1p insulin", "age²", "glucose × BMI", "age × pregnancies"]
BASE = list(range(8))
SETS = dict(M0=BASE, M1=BASE, M2=BASE+[8, 9, 10], M3=BASE+[11, 12],
            M4=list(range(13)), M5=[0, 1, 5, 6, 7, 11])


def columns(R, fill):
    R = np.array(R, float)
    if R.ndim != 2 or R.shape[1] != 8 or not np.isfinite(R).all() or (R < 0).any():
        raise ValueError("invalid measurements")
    j = CAN_BE_MISSING
    R[:, j] = np.where(R[:, j] == 0, fill, R[:, j])
    p, g, _, _, i, bmi, _, a = R.T
    return np.c_[R, g*g, np.log1p(i), a*a, g*bmi, a*p]
