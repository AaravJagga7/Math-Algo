from time import perf_counter
import numpy as np


def solve(obj, method="newton", *, start=None, tol=1e-6, cap=10000, rate=1.,
          h=1e-5, shrink=.5, armijo=1e-4, trace=True, relative=False, damp=False):
    b = np.zeros(obj.X.shape[1]) if start is None else np.array(start, float)
    if (method not in ("gd", "backtracking", "newton", "damped", "fd", "irls")
            or b.shape != (obj.X.shape[1],) or not np.isfinite(b).all()
            or not np.isfinite([rate, h, tol]).all() or min(rate, h, tol) <= 0
            or not 0 < shrink < 1 or not 0 < armijo < 1
            or isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap < 0):
        raise ValueError("invalid solver configuration")
    obj.count = dict.fromkeys(obj.count, 0)
    rows, status, last = [], "iteration_limit", None
    t0 = perf_counter()
    alpha = size = 0.
    skew = None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            f = obj.loss(b)
            for k in range(cap+1):
                g = obj.grad(b)
                norm = float(np.linalg.norm(g, np.inf))
                if not np.isfinite([norm, f, size]).all():
                    raise FloatingPointError
                last = dict(iteration=k, loss=float(f), gradient=norm, step=size,
                            alpha=alpha, seconds=perf_counter()-t0, asymmetry=skew)
                if trace:
                    rows.append(dict(last, beta=b.tolist()))
                if relative and k == 0:
                    tol *= np.linalg.norm(g)
                if (np.linalg.norm(g) if relative else norm) <= tol:
                    status = "converged"
                    break
                if k == cap:
                    break
                if method in ("gd", "backtracking"):
                    d = -g
                elif method == "irls":
                    d = obj.irls(b)
                else:
                    if method == "fd":
                        H, skew = obj.fd(b, h)
                    else:
                        H = obj.hess(b)
                    d = np.linalg.solve(H, -g)
                alpha = rate if method in ("gd", "backtracking") else 1.
                for _ in range(60):
                    trial = b + alpha*d
                    value = obj.loss(trial)
                    if (not damp and method not in ("damped", "backtracking")) or value <= f + armijo*alpha*(g@d) + 1e-15*abs(f):
                        break
                    alpha *= shrink
                else:
                    status = "line_search_failed"
                    break
                size = float(np.linalg.norm(alpha*d))
                if not np.isfinite(trial).all() or not np.isfinite([size, value]).all():
                    raise FloatingPointError
                b, f = trial, value
    except np.linalg.LinAlgError:
        status = "singular"
    except FloatingPointError as exc:
        status = "weight_underflow" if str(exc) == "weight_underflow" else "nonfinite"
    return dict(method=method, status=status, seconds=perf_counter()-t0, final=last,
                counts=obj.count.copy(), beta=b.tolist(), trace=rows)
