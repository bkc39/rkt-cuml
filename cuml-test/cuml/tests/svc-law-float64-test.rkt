#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svm-data.rkt" kkt-cases)
         (only-in "private/svm-oracle.rkt" cases-of check-cases check-kkt))

(test-gpu "the KKT law on the float64 grid"
  (check-cases (cases-of (kkt-cases) #:dtypes '(float64)) check-kkt))
