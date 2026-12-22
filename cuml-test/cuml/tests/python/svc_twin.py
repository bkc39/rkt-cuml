"""Twin of cuml/tests/svc-twin-*.rkt: cuML-Python's SVC on the rows as sent,
and sklearn's on their float64 copy."""

import numpy as np
from cuml.svm import SVC as CuSVC
from sklearn.multiclass import _ovr_decision_function
from sklearn.svm import SVC as SkSVC
from sklearn.utils.class_weight import compute_class_weight
from twin_common import (
    from_bits,
    host,
    params_of,
    put,
    put_variance,
    recording_variance,
    run,
)


def inputs(case):
    dt = case["dtype"]
    n = len(case["y"])
    X = np.ascontiguousarray(from_bits(case["X"], dt).reshape(n, -1))
    y = np.asarray(case["y"], dtype=np.int32)
    w = None if case["w"] is None else from_bits(case["w"], dt)
    return X, y, w


def settings(case):
    return {
        "kernel": case["kernel"],
        "degree": case["degree"],
        "gamma": case["gamma"],
        "coef0": case["coef0"],
        "C": case["C"],
        "tol": case["tol"],
        "cache_size": case["cache_size"],
        "class_weight": class_weight_of(case),
    }


def class_weight_of(case):
    given = case.get("class_weight")
    if isinstance(given, list):
        return {int(label): float(v) for label, v in given}
    return given


def problems(k, shape):
    if shape == "ovo":
        return [(i, j) for i in range(k) for j in range(i + 1, k)]
    return [(-1, c) for c in range(k)]


def estimators_of(m):
    return m._multiclass.multiclass_estimator.estimators_


def fit_recording_variances(model, X, y, w):
    plain = CuSVC._get_gamma

    def recorded(self, X):
        self.variance = X.var().item() if self.gamma == "scale" else None
        return plain(self, X)

    CuSVC._get_gamma = recorded
    try:
        return model.fit(X, y, sample_weight=w)
    finally:
        CuSVC._get_gamma = plain


def cuml_multiclass_fit(case):
    X, y, w = inputs(case)
    model = CuSVC(
        **settings(case), decision_function_shape=case["shape"], output_type="numpy"
    )
    m = fit_recording_variances(model, X, y, w)
    ests = estimators_of(m)
    out = {
        "support": [int(i) for i in np.asarray(host(m.support_)).ravel()],
        "n_iter": [int(i) for i in np.asarray(host(m.n_iter_)).ravel()],
        "predict": [int(v) for v in np.asarray(host(m.predict(X))).ravel()],
    }
    put(out, "decision", np.asarray(host(m.decision_function(X))))
    put(out, "intercept", np.asarray(host(m.intercept_), dtype=X.dtype))
    put(out, "gammas", np.asarray([e._gamma for e in ests], dtype=np.float64))
    if all(getattr(e, "variance", None) is not None for e in ests):
        put(out, "variances", np.asarray([e.variance for e in ests], dtype=X.dtype))
    return out


def cuml_pairs_fit(case):
    X, y, w = inputs(case)
    k = case["k"]
    gram = case["kernel"] == "precomputed"
    decisions, support, intercept, n_iter = [], [], [], []
    for (negative, positive), gamma in zip(problems(k, case["shape"]), case["gammas"]):
        idx = (
            np.arange(len(y))
            if negative < 0
            else np.nonzero((y == negative) | (y == positive))[0]
        )
        given = dict(settings(case), gamma=gamma, class_weight=None)
        e = CuSVC(**given, output_type="numpy").fit(
            X[np.ix_(idx, idx)] if gram else X[idx],
            (y[idx] == positive).astype(np.int32),
            sample_weight=None if w is None else w[idx],
        )
        decisions.append(
            np.asarray(host(e.decision_function(X[:, idx] if gram else X))).ravel()
        )
        support.extend(int(i) for i in idx[np.asarray(host(e.support_)).ravel()])
        intercept.extend(np.asarray(host(e.intercept_), dtype=X.dtype).ravel())
        n_iter.append(int(np.asarray(host(e.n_iter_)).ravel()[0]))
    raw = np.vstack(decisions).T
    D = (
        _ovr_decision_function((raw >= 0).astype(int), raw, k)
        if case["shape"] == "ovo"
        else raw
    )
    out = {
        "support": support,
        "n_iter": n_iter,
        "predict": [int(v) for v in D.argmax(1)],
    }
    put(out, "decision", D)
    put(out, "intercept", np.asarray(intercept, dtype=X.dtype))
    return out


def sklearn_multiclass_fit(case):
    X, y, _ = inputs(case)
    test = (
        from_bits(case["test"], case["dtype"])
        .reshape(-1, X.shape[1])
        .astype(np.float64)
    )
    m = SkSVC(**settings(case), break_ties=False).fit(X.astype(np.float64), y)
    return {
        "gamma": float(m._gamma),
        "decision": [[float(v) for v in row] for row in m.decision_function(test)],
        "predict": [int(v) for v in m.predict(test)],
    }


def ovr_decision(case):
    k = case["k"]
    D = from_bits(case["D"], "float64").reshape(case["m"], -1)
    T = _ovr_decision_function((D >= 0).astype(int), D, k)
    out = {"predict": [int(v) for v in T.argmax(1)]}
    put(out, "decision", T)
    return out


def class_weight(case):
    y = np.asarray(case["y"], dtype=np.int64)
    out = {}
    put(
        out, "class_weight", compute_class_weight("balanced", classes=np.unique(y), y=y)
    )
    return out


def cuml_fit(case):
    X, y, w = inputs(case)
    model = recording_variance(CuSVC)(**settings(case), output_type="numpy")
    m = model.fit(X, y, sample_weight=w)
    out = {
        "gamma": float(m._gamma),
        "support": [int(i) for i in np.asarray(host(m.support_)).ravel()],
        "n_iter": int(np.asarray(host(m.n_iter_)).ravel()[0]),
        "predict": [int(v) for v in np.asarray(host(m.predict(X))).ravel()],
    }
    put(out, "gamma64", np.asarray([m._gamma], dtype=np.float64))
    put_variance(out, m, X.dtype)
    put(out, "support_vectors", np.asarray(host(m.support_vectors_), dtype=X.dtype))
    put(out, "dual_coef", np.asarray(host(m.dual_coef_), dtype=X.dtype))
    put(out, "intercept", np.asarray(host(m.intercept_), dtype=X.dtype))
    put(out, "decision", np.asarray(host(m.decision_function(X)), dtype=X.dtype))
    return out


def sklearn_fit(case):
    X, y, _ = inputs(case)
    m = SkSVC(**settings(case)).fit(X.astype(np.float64), y)
    return {
        "decision": [float(v) for v in m.decision_function(X.astype(np.float64))],
        "predict": [int(v) for v in m.predict(X.astype(np.float64))],
        "support": [int(i) for i in m.support_],
    }


if __name__ == "__main__":
    run(
        {
            "cuml-fit": cuml_fit,
            "sklearn-fit": sklearn_fit,
            "cuml-multiclass-fit": cuml_multiclass_fit,
            "cuml-pairs-fit": cuml_pairs_fit,
            "sklearn-multiclass-fit": sklearn_multiclass_fit,
            "ovr-decision": ovr_decision,
            "class-weight": class_weight,
            "params": params_of(CuSVC),
        }
    )
