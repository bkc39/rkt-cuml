"""Twin of cuml/tests/forest-model-twin-test.rkt: cuml's forests cross as
Treelite bytes, and Treelite reads and rewrites the bytes Racket wrote."""

import base64

import cupy as cp
import numpy as np
import nvforest
import treelite
import treelite.sklearn
from cuml.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn import ensemble
from twin_common import from_bits, put, run


def fit_bytes(case):
    n = case["rows"]
    X = from_bits(case["X"], case["dtype"]).reshape(n, -1)
    settings = {"n_estimators": case["trees"], "max_depth": 6, "random_state": 7}
    if case["classes"]:
        y = np.asarray(case["y"], dtype=np.int32)
        forest = RandomForestClassifier(n_streams=1, **settings)
    else:
        y = np.asarray(case["y"], dtype=case["dtype"])
        forest = RandomForestRegressor(n_streams=1, **settings)
    model = forest.fit(X, y).as_treelite()
    return {
        "bytes": base64.b64encode(model.serialize_bytes()).decode(),
        "trees": model.num_tree,
        "features": model.num_feature,
    }


def fit_missing(case):
    X = from_bits(case["X"], "float64").reshape(case["rows"], -1)
    forest = getattr(ensemble, case["estimator"])(n_estimators=20, random_state=0)
    model = treelite.sklearn.import_model(forest.fit(X, case["y"]))
    return {"bytes": base64.b64encode(model.serialize_bytes()).decode()}


def reserialize(case):
    model = treelite.Model.deserialize_bytes(base64.b64decode(case["bytes"]))
    return {"bytes": base64.b64encode(model.serialize_bytes()).decode()}


def predict_bytes(case):
    X = cp.asarray(from_bits(case["X"], case["dtype"]).reshape(case["rows"], -1))
    host = treelite.Model.deserialize_bytes(base64.b64decode(case["bytes"]))
    model = nvforest.load_from_treelite_model(host, device="gpu")
    predict = getattr(model, "predict_proba", model.predict)
    out = {"leaf_ids": cp.asnumpy(model.apply(X)).astype(np.int32).ravel().tolist()}
    put(out, "values", predict(X))
    put(out, "per_tree", model.predict_per_tree(X))
    return out


if __name__ == "__main__":
    run(
        {
            "fit_bytes": fit_bytes,
            "fit_missing": fit_missing,
            "predict_bytes": predict_bytes,
            "reserialize": reserialize,
        },
        versions_of=("nvforest", "treelite"),
    )
