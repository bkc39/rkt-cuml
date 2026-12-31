#lang info

#|review: ignore|#

(define collection 'multi)
(define version "0.1")
(define deps '("base"))
(define build-deps
  '("at-exp-lib" "cuml-cluster-lib"
                 "cuml-core-lib"
                 "cuml-decomposition-lib"
                 "cuml-doc"
                 "cuml-ensemble-lib"
                 "cuml-lib"
                 "cuml-linear-model-lib"
                 "cuml-manifold-lib"
                 "cuml-metrics-lib"
                 "cuml-neighbors-lib"
                 "cuml-preprocessing-lib"
                 "cuml-svm-lib"
                 "data-lib"
                 ("datasets-core" #:version "0.2")
                 "datasets"
                 "math-lib"
                 "pict-lib"
                 ("raft" #:version "0.3")
                 "rackunit-lib"
                 "sandbox-lib"
                 "threading-lib"))
(define pkg-desc "Tests for cuml")
(define pkg-authors '(bkc))
(define license 'Apache-2.0)
