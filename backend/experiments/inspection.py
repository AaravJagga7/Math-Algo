"""Bounded diagnostic replay. Never called inside a timed solve."""
import numpy as np
from backend.mathematics import Objective, curvature


def checkpoints(obj, run, h=1e-5):
    rows = run["trace"]
    if not rows or len(run["beta"]) > 33:
        return []
    out = []
    probe = Objective(obj.X, obj.y, obj.pen[-1] if len(obj.pen)>1 else 0.)
    for k in sorted({0, len(rows)//2, len(rows)-1}):
        row = rows[k]
        b = np.array(row["beta"])
        g = probe.grad(b)
        info = curvature(probe, b, h)
        H = np.array(info["matrix"])
        item = dict(iteration=k, beta=row["beta"], loss=row["loss"], gradient=g.tolist(),
                    diagnostics=info, status=run["status"] if k==len(rows)-1 else "accepted")
        if run["method"] == "fd":
            H = probe.fd(b, h)[0]
            item["approximation"] = H.tolist()
        if k+1 < len(rows):
            nxt = rows[k+1]
            step = np.array(nxt["beta"])-b
            d = step/nxt["alpha"]
            gd = run["method"] in ("gd", "backtracking")
            item.update(alpha=nxt["alpha"], correction=step.tolist(), direction=d.tolist(),
                        predicted=float(-g@step-.5*step@H@step), actual=row["loss"]-nxt["loss"],
                        residual=None if gd else float(np.linalg.norm(H@d+g)))
        out.append(item)
    return out
