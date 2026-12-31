"""Twin of cuml/tests/forest-model-twin-test.rkt: cuml's forests cross as
Treelite bytes, and Treelite reads and rewrites the bytes Racket wrote."""

import base64

import numpy as np
import treelite
import treelite.sklearn
from cuml.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn import ensemble
from twin_common import from_bits, run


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


if __name__ == "__main__":
    run(
        {
            "fit_bytes": fit_bytes,
            "fit_missing": fit_missing,
            "reserialize": reserialize,
        },
        versions_of=("nvforest", "treelite"),
    )
