"""Twin of cuml/tests/svr-twin-*.rkt: cuML-Python's SVR on the rows as sent,
and sklearn's on their float64 copy."""

import numpy as np
from cuml.svm import SVR as CuSVR
from sklearn.svm import SVR as SkSVR
from twin_common import (
    host,
    inputs,
    params_of,
    put,
    put_variance,
    recording_variance,
    run,
)


def settings(case):
    return {
        "kernel": case["kernel"],
        "degree": case["degree"],
        "gamma": case["gamma"],
        "coef0": case["coef0"],
        "C": case["C"],
        "tol": case["tol"],
        "epsilon": case["epsilon"],
        "cache_size": case["cache_size"],
    }


def cuml_fit(case):
    X, y, w = inputs(case)
    X = np.ascontiguousarray(X)
    model = recording_variance(CuSVR)(**settings(case), output_type="numpy")
    m = model.fit(X, y, sample_weight=w)
    out = {
        "support": [int(i) for i in np.asarray(host(m.support_)).ravel()],
        "n_iter": int(m.n_iter_),
    }
    put(out, "gamma64", np.asarray([m._gamma], dtype=np.float64))
    put_variance(out, m, X.dtype)
    put(out, "support_vectors", np.asarray(host(m.support_vectors_), dtype=X.dtype))
    put(out, "dual_coef", np.asarray(host(m.dual_coef_), dtype=X.dtype))
    put(out, "intercept", np.asarray(host(m.intercept_), dtype=X.dtype))
    put(out, "predict", np.asarray(host(m.predict(X)), dtype=X.dtype))
    return out


def sklearn_fit(case):
    X, y, _ = inputs(case)
    X64 = X.astype(np.float64)
    m = SkSVR(**settings(case)).fit(X64, y.astype(np.float64))
    return {
        "predict": [float(v) for v in m.predict(X64)],
        "support": [int(i) for i in m.support_],
    }


if __name__ == "__main__":
    run({"cuml-fit": cuml_fit, "sklearn-fit": sklearn_fit, "params": params_of(CuSVR)})
