"""Twin of cuml/tests/random-forest-classifier-twin-*.rkt: Python cuML's
classifier, its forest as Treelite bytes, and scikit-learn's trees."""

import base64

import cupy as cp
import numpy as np
from cuml.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestClassifier as SkRandomForestClassifier
from twin_common import from_bits, host, params_of, put, run


def matrix(bits, dtype, columns):
    return from_bits(bits, dtype).reshape(-1, columns)


def settings(case):
    given = dict(case["settings"])
    if isinstance(given.get("class_weight"), list):
        given["class_weight"] = dict(map(tuple, given["class_weight"]))
    return given


def problem(fixtures, case):
    p = fixtures[case["fixture"]]
    X, query = (matrix(p[k], case["dtype"], p["columns"]) for k in ("X", "query"))
    return X, np.asarray(p["y"], dtype=np.int32), query


def cuml_fit(fixtures, case):
    X, y, query = problem(fixtures, case)
    given = case["weights"]
    w = None if given is None else from_bits(given, case["dtype"])
    m = RandomForestClassifier(**settings(case)).fit(cp.asarray(X), y, sample_weight=w)
    out = {
        "bytes": base64.b64encode(m.as_treelite().serialize_bytes()).decode(),
        "predict": [int(v) for v in host(m.predict(query))],
        "score": float(m.score(X, y)),
    }
    put(out, "importances", m.feature_importances_)
    put(out, "proba", m.predict_proba(query))
    put(out, "log_proba", m.predict_log_proba(query))
    return out


def sklearn_fit(fixtures, case):
    X, y, query = problem(fixtures, case)
    given = settings(case)
    m = SkRandomForestClassifier(criterion=given.pop("split_criterion"), **given)
    m.fit(X, y)
    trees = [e.tree_ for e in m.estimators_]
    return {
        "predict": [int(v) for v in m.predict(query)],
        "features": [int(t.feature[0]) for t in trees],
        "thresholds": [float(t.threshold[0]) for t in trees],
    }


if __name__ == "__main__":
    params = params_of(RandomForestClassifier)
    run(
        {"cuml-fit": cuml_fit, "sklearn-fit": sklearn_fit, "params": params},
        fixtures=True,
    )
