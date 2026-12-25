"""Twin of cuml/tests/kmeans-twin-test.rkt: cuml.KMeans fits and applies the
data and parameters the Racket side used, and scikit-learn scores the labels.
cuML 26.12 sums the weights as given in the inertia and the score, where Racket
rescales them to sum to the sample count, so both are rescaled here; and its
transform gives distances where Racket gives their squares."""

import numpy as np
from sklearn.metrics import adjusted_rand_score
from twin_common import host, params_of, run

import cuml


def weights(case, dtype):
    w = case.get("sample_weight")
    return None if w is None else np.asarray(w, dtype=dtype)


def per_sample(total, w):
    return float(total if w is None else total * len(w) / w.sum(dtype=np.float64))


def fit(case):
    dtype = np.dtype(case["dtype"])
    X = np.asarray(case["X"], dtype=dtype)
    init = case["init"]
    if isinstance(init, list):
        init = np.asarray(init, dtype=dtype)
    w = weights(case, dtype)
    km = cuml.KMeans(
        n_clusters=case["n_clusters"],
        init=init,
        n_init=case["n_init"],
        max_iter=case["max_iter"],
        tol=case["tol"],
        random_state=case["random_state"],
        oversampling_factor=case["oversampling_factor"],
        max_samples_per_batch=case["max_samples_per_batch"],
        output_type="numpy",
    ).fit(X, sample_weight=w)
    labels = host(km.labels_).astype(np.int64)
    return {
        "labels": labels.tolist(),
        "centroids": host(km.cluster_centers_).astype(np.float64).tolist(),
        "inertia": per_sample(km.inertia_, w),
        "n_iter": int(km.n_iter_),
        "ari": float(adjusted_rand_score(case["labels"], labels)),
    }


def apply(case):
    dtype = np.dtype(case["dtype"])
    Y = np.asarray(case["Y"], dtype=dtype)
    C = np.asarray(case["centroids"], dtype=dtype)
    w = weights(case, dtype)
    km = cuml.KMeans(
        n_clusters=C.shape[0], init=C, n_init=1, max_iter=0, output_type="numpy"
    ).fit(Y)
    return {
        "labels": host(km.predict(Y)).astype(np.int64).tolist(),
        "transform": np.square(host(km.transform(Y)).astype(np.float64)).tolist(),
        "score": float(km.score(Y)),
        "weighted_score": per_sample(km.score(Y, sample_weight=w), w),
    }


if __name__ == "__main__":
    run({"fit": fit, "apply": apply, "params": params_of(cuml.KMeans)})
