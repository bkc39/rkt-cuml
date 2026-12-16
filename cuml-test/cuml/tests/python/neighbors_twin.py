"""Twin of cuml/tests/neighbors-twin-*.rkt: cuML-Python's brute-force
NearestNeighbors on the rows as sent, and sklearn's on their float64 copy."""

import math

import numpy as np
from cuml.neighbors import NearestNeighbors as CuNN
from sklearn.neighbors import NearestNeighbors as SkNN
from twin_common import from_bits, host, params_of, put, run


def rows(case, key):
    if case[key] is None:
        return None
    return np.ascontiguousarray(
        from_bits(case[key], case["dtype"]).reshape(-1, case["d"])
    )


def settings(case):
    p = math.inf if case["p"] == "inf" else case["p"]
    return {
        "n_neighbors": case["k"],
        "algorithm": "brute",
        "metric": case["metric"],
        "p": p,
    }


def effective_p(m):
    p = (m.effective_metric_params_ or {}).get("p")
    return None if p is None else float(p)


def cuml_kneighbors(case):
    X, Q = rows(case, "X"), rows(case, "Q")
    m = CuNN(**settings(case), output_type="numpy").fit(X)
    D, I = m.kneighbors(Q)
    out = {
        "indices": np.asarray(host(I), dtype=np.int64).tolist(),
        "effective_metric": m.effective_metric_,
        "effective_p": effective_p(m),
    }
    put(out, "distances", np.asarray(host(D), dtype=np.float32))
    return out


def sklearn_kneighbors(case):
    X, Q = rows(case, "X"), rows(case, "Q")
    m = SkNN(**settings(case)).fit(X.astype(np.float64))
    D, I = m.kneighbors(None if Q is None else Q.astype(np.float64))
    return {"distances": D.tolist(), "indices": I.tolist()}


if __name__ == "__main__":
    run(
        {
            "cuml-kneighbors": cuml_kneighbors,
            "sklearn-kneighbors": sklearn_kneighbors,
            "params": params_of(CuNN),
        }
    )
