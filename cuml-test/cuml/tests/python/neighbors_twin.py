"""Twin of cuml/tests/neighbors-twin-*.rkt: cuML-Python's NearestNeighbors on
the rows as sent, and sklearn's on their float64 copy; ivf-raw records
upstream IVF behaviour (padding, k > 256, correlation, a failed launch),
and rbc-radius-raw upstream radius search (missed pairs, padding read as
neighbours), not parity. A self search's rows are put in distance order:
where a sample's own distance is not exactly 0, _drop_self_edges leaves
another sample's distance in its place."""

import math

import cupy as cp
import numpy as np
from cuml.neighbors import NearestNeighbors as CuNN
from cuml.neighbors.nearest_neighbors import RBCIndex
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
        "algorithm": case.get("algorithm", "brute"),
        "metric": case["metric"],
        "p": p,
    }


def effective_p(m):
    p = (m.effective_metric_params_ or {}).get("p")
    return None if p is None else float(p)


def in_distance_order(D, I):
    order = np.argsort(D, axis=1, kind="stable")
    return np.take_along_axis(D, order, 1), np.take_along_axis(I, order, 1)


def cuml_kneighbors(case):
    X, Q = rows(case, "X"), rows(case, "Q")
    m = CuNN(**settings(case), output_type="numpy").fit(X)
    D, I = (np.asarray(host(a)) for a in m.kneighbors(Q))
    if Q is None:
        D, I = in_distance_order(D, I)
    out = {
        "indices": I.astype(np.int64).tolist(),
        "effective_metric": m.effective_metric_,
        "effective_p": effective_p(m),
    }
    put(out, "distances", np.asarray(host(D), dtype=np.float32))
    return out


def cuml_rbc(case):
    return cuml_kneighbors(dict(case, algorithm="rbc"))


def fit_method(case):
    m = CuNN(**dict(settings(case), algorithm="auto")).fit(rows(case, "X"))
    return {"fit_method": m._fit_method}


def ivf_raw(case):
    X = cp.asarray(rows(case, "X"))
    Q = cp.asarray(rows(case, "Q"))
    X0, Q0 = X.copy(), Q.copy()
    try:
        m = CuNN(
            **dict(settings(case), algorithm=case["algorithm"]),
            algo_params=case["params"],
            output_type="numpy",
        ).fit(X)
        D, I = m.kneighbors(Q)
    except RuntimeError as e:
        return {"error": str(e)}
    out = {
        "indices": np.asarray(host(I), dtype=np.int64).tolist(),
        "x_changed": int(cp.count_nonzero(X != X0)),
        "q_changed": int(cp.count_nonzero(Q != Q0)),
    }
    put(out, "distances", np.asarray(host(D), dtype=np.float32))
    return out


def csr_of(G):
    return G.get() if hasattr(G, "get") else G


def cuml_graph(case):
    X, Q = rows(case, "X"), rows(case, "Q")
    m = CuNN(**settings(case), output_type="numpy").fit(X)
    G = csr_of(m.kneighbors_graph(Q, case["k"], case["mode"]))
    out = {
        "shape": list(G.shape),
        "indptr": np.asarray(G.indptr).tolist(),
        "indices": np.asarray(G.indices).tolist(),
        "dtypes": [str(G.data.dtype), str(G.indices.dtype), str(G.indptr.dtype)],
    }
    put(out, "data", np.asarray(G.data))
    return out


def sklearn_graph(case):
    X, Q = rows(case, "X"), rows(case, "Q")
    m = SkNN(**settings(case)).fit(X.astype(np.float64))
    G = m.kneighbors_graph(
        None if Q is None else Q.astype(np.float64), case["k"], "distance"
    )
    rows_of = range(len(G.indptr) - 1)
    span = [slice(G.indptr[i], G.indptr[i + 1]) for i in rows_of]
    return {
        "distances": [G.data[s].tolist() for s in span],
        "indices": [G.indices[s].tolist() for s in span],
    }


def csr_rows(indptr, indices):
    return [
        sorted(indices[indptr[i] : indptr[i + 1]].tolist())
        for i in range(len(indptr) - 1)
    ]


def cuml_radius_graph(case):
    X, Q = rows(case, "X"), rows(case, "Q")
    m = CuNN(algorithm=case["algorithm"], radius=case["radius"]).fit(X)
    G = csr_of(m.radius_neighbors_graph(Q))
    indptr = np.asarray(G.indptr)
    return {
        "shape": list(G.shape),
        "rows": csr_rows(indptr, np.asarray(G.indices)),
        "dtypes": [str(G.data.dtype), str(G.indices.dtype), str(G.indptr.dtype)],
    }


def sklearn_radius_graph(case):
    X, Q = rows(case, "X"), rows(case, "Q")
    m = SkNN(radius=case["radius"]).fit(X.astype(np.float64))
    G = m.radius_neighbors_graph(
        None if Q is None else Q.astype(np.float64), mode="distance"
    )
    span = [slice(G.indptr[i], G.indptr[i + 1]) for i in range(len(G.indptr) - 1)]
    return {
        "distances": [G.data[s].tolist() for s in span],
        "indices": [G.indices[s].tolist() for s in span],
    }


def rbc_radius_raw(case):
    X, Q = rows(case, "X"), rows(case, "Q")
    index = RBCIndex.build(cp.asarray(X), "euclidean")
    A = index.radius_neighbors_graph(cp.asarray(Q), float(case["radius"]))
    indptr = cp.asnumpy(A.indptr).astype(np.int64)
    found = csr_rows(indptr, cp.asnumpy(A.indices).astype(np.int64))
    return {
        "degrees": np.diff(indptr).tolist(),
        "duplicates": sum(len(r) - len(set(r)) for r in found),
        "rows": found,
    }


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
            "cuml-graph": cuml_graph,
            "sklearn-graph": sklearn_graph,
            "params": params_of(CuNN),
            "cuml-rbc": cuml_rbc,
            "fit-method": fit_method,
            "ivf-raw": ivf_raw,
            "cuml-radius-graph": cuml_radius_graph,
            "sklearn-radius-graph": sklearn_radius_graph,
            "rbc-radius-raw": rbc_radius_raw,
        }
    )
