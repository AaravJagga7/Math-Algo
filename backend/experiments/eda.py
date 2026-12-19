"""Aggregate-only descriptive analysis. No fitted state enters training."""
import numpy as np
from backend.model import FEATURES, CAN_BE_MISSING


def ranks(a):
    _, inv, n = np.unique(a, return_inverse=True, return_counts=True)
    return (n.cumsum() - (n-1)/2)[inv]


def describe(a):
    if not len(a):
        return {"n":0}
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    gap = 1.5*(q3-q1)
    return dict(n=len(a), minimum=a.min(), maximum=a.max(), mean=a.mean(),
                sd=a.std(ddof=1) if len(a)>1 else None, q1=q1, median=med, q3=q3,
                low_outliers=int(sum(a<q1-gap)), high_outliers=int(sum(a>q3+gap)))


def summarize(R, y, bins=12):
    missing = np.zeros(R.shape, int)
    missing[:, CAN_BE_MISSING] = R[:, CAN_BE_MISSING]==0
    A = np.where(missing, np.nan, R).astype(float)
    if not np.isfinite(A).any(axis=0).all():
        raise ValueError("unobserved EDA column")
    filled = np.where(missing, np.nanmedian(A, axis=0), A)
    centered = filled-filled.mean(0)
    rank = int(np.linalg.matrix_rank(centered))
    vif = []
    features = []
    for j, name in enumerate(FEATURES):
        target = centered[:, j]
        others = np.delete(centered, j, axis=1)
        residual = target-others@np.linalg.lstsq(others,target,rcond=None)[0]
        rss, total = float(residual@residual), float(target@target)
        vif.append(total/rss if rss > np.finfo(float).eps*total else None)
        keep = np.isfinite(A[:,j])
        vals = A[keep,j]
        edges = np.histogram_bin_edges(vals, bins=bins)
        groups = []
        for c in (0,1):
            sample = A[keep & (y==c), j]
            groups.append(dict(stats=describe(sample), counts=np.histogram(sample,edges)[0].tolist()))
        features.append(dict(name=name, missing=int(missing[:,j].sum()),
                             percent=100*float(missing[:,j].mean()), stats=describe(vals),
                             edges=edges.tolist(), groups=groups))
    matrix = np.c_[A, y]
    matrices = {k: [] for k in ("pearson","spearman","covariance","pairs")}
    for a in matrix.T:
        for rows in matrices.values():
            rows.append([])
        for b in matrix.T:
            keep = np.isfinite(a+b)
            x,z = a[keep],b[keep]
            ok = len(x)>1 and np.ptp(x)>0 and np.ptp(z)>0
            matrices["pairs"][-1].append(len(x))
            matrices["covariance"][-1].append(float(np.cov(x,z)[0,1]) if len(x)>1 else None)
            for key, transform in (("pearson",np.asarray),("spearman",ranks)):
                value = np.corrcoef(transform(x),transform(z))[0,1] if ok else None
                matrices[key][-1].append(value)
    _, counts = np.unique(np.c_[R,y],axis=0,return_counts=True)
    return dict(rows=len(R), classes=np.bincount(y.astype(int),minlength=2).tolist(),
                repeated_rows=int(len(R)-len(counts)), duplicate_groups=int(sum(counts>1)),
                repeated_inputs=len(R)-len(np.unique(R,axis=0)), features=features,
                comissing=(missing.T@missing).tolist(), matrices=matrices, vif=vif, rank=rank)


def validate(result):
    for scope in ("development","full"):
        block=result[scope]
        if sum(block["classes"]) != block["rows"] or len(block["features"])!=8:
            raise ValueError("invalid EDA totals")
        for name,f in zip(FEATURES,block["features"]):
            if f["name"]!=name or len(f["groups"])!=2 or not 2<=len(f["edges"])<=101:
                raise ValueError("invalid EDA feature")
            if sum(sum(g["counts"]) for g in f["groups"])+f["missing"]!=block["rows"]:
                raise ValueError("invalid histogram totals")
            for g in f["groups"]:
                if len(g["counts"])+1 != len(f["edges"]) or sum(g["counts"]) != g["stats"]["n"]:
                    raise ValueError("invalid group counts")
        for k in ("pearson","spearman","covariance","pairs"):
            if np.shape(block["matrices"][k])!=(9,9):
                raise ValueError("invalid association matrix")
        if np.shape(block["comissing"])!=(8,8) or len(block["vif"])!=8:
            raise ValueError("invalid missingness or VIF")
