"""Twin of cuml/tests/random-forest-classifier-twin-*.rkt: Python cuML's
classifier, its forest as Treelite bytes, and scikit-learn's trees. Twin of
random-forest-regressor-twin-*.rkt too: the same of the regressors."""

import base64

import cupy as cp
import numpy as np
from cuml.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier as SkRandomForestClassifier
from sklearn.ensemble import RandomForestRegressor as SkRandomForestRegressor
from twin_common import from_bits, host, params_of, put, run


def matrix(bits, dtype, columns):
    return from_bits(bits, dtype).reshape(-1, columns)


def settings(case):
    given = dict(case["settings"])
    if isinstance(given.get("class_weight"), list):
        given["class_weight"] = dict(map(tuple, given["class_weight"]))
    return given


def problem(fixtures, case, y_dtype=np.int32):
    p = fixtures[case["fixture"]]
    X, query = (matrix(p[k], case["dtype"], p["columns"]) for k in ("X", "query"))
    return X, np.asarray(p["y"], dtype=y_dtype), query


def fitted(model, case, X, y):
    given = case["weights"]
    w = None if given is None else from_bits(given, case["dtype"])
    m = model(**settings(case)).fit(cp.asarray(X), y, sample_weight=w)
    out = {
        "bytes": base64.b64encode(m.as_treelite().serialize_bytes()).decode(),
        "score": float(m.score(X, y)),
    }
    put(out, "importances", m.feature_importances_)
    return m, out


def put_oob(out, m, array):
    if m.oob_score:
        out["oob_score"] = float(m.oob_score_)
        put(out, "oob", getattr(m, array))


def cuml_fit(fixtures, case):
    X, y, query = problem(fixtures, case)
    m, out = fitted(RandomForestClassifier, case, X, y)
    out["predict"] = [int(v) for v in host(m.predict(query))]
    put(out, "proba", m.predict_proba(query))
    put(out, "log_proba", m.predict_log_proba(query))
    put_oob(out, m, "oob_decision_function_")
    return out


def cuml_regress(fixtures, case):
    X, y, query = problem(fixtures, case, case["dtype"])
    m, out = fitted(RandomForestRegressor, case, X, cp.asarray(y))
    put(out, "predict", m.predict(query))
    put_oob(out, m, "oob_prediction_")
    return out


def sklearn_trees(model, criterion, given, X, y, query):
    m = model(criterion=criterion, **given).fit(X, y)
    trees = [e.tree_ for e in m.estimators_]
    return {
        "predict": m.predict(query).tolist(),
        "features": [int(t.feature[0]) for t in trees],
        "thresholds": [float(t.threshold[0]) for t in trees],
    }


def sklearn_fit(fixtures, case):
    given = settings(case)
    criterion = given.pop("split_criterion")
    data = problem(fixtures, case)
    return sklearn_trees(SkRandomForestClassifier, criterion, given, *data)


def sklearn_regress(fixtures, case):
    given = settings(case)
    criterion = given.pop("split_criterion")
    data = problem(fixtures, case, case["dtype"])
    name = {"mse": "squared_error"}.get(criterion, criterion)
    return sklearn_trees(SkRandomForestRegressor, name, given, *data)


if __name__ == "__main__":
    run(
        {
            "cuml-fit": cuml_fit,
            "cuml-regress": cuml_regress,
            "sklearn-fit": sklearn_fit,
            "sklearn-regress": sklearn_regress,
            "params": params_of(RandomForestClassifier),
            "regressor-params": params_of(RandomForestRegressor),
        },
        fixtures=True,
    )
