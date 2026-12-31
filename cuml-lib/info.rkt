#lang info

#|review: ignore|#

(define collection 'multi)
(define version "0.1")
(define deps
  '("base" ("raft" #:version "0.3")
           "cuml-core-lib"
           "cuml-cluster-lib"
           "cuml-decomposition-lib"
           "cuml-ensemble-lib"
           "cuml-linear-model-lib"
           "cuml-manifold-lib"
           "cuml-metrics-lib"
           "cuml-neighbors-lib"
           "cuml-preprocessing-lib"
           "cuml-svm-lib"
           ("datasets-core" #:version "0.1")))
(define implies
  '("cuml-core-lib" "cuml-cluster-lib"
                    "cuml-decomposition-lib"
                    "cuml-ensemble-lib"
                    "cuml-linear-model-lib"
                    "cuml-manifold-lib"
                    "cuml-metrics-lib"
                    "cuml-neighbors-lib"
                    "cuml-preprocessing-lib"
                    "cuml-svm-lib"))
(define pkg-desc "Racket bindings to NVIDIA cuML (no documentation)")
(define pkg-authors '(bkc))
(define license 'Apache-2.0)
