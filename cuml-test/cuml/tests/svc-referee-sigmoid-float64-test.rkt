#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svm-data.rkt" kkt-cases)
         (only-in "private/svm-oracle.rkt" check-referee))

(test-gpu "the float64 sigmoid decisions are within B of the exact decision"
  (check-referee (kkt-cases) '(sigmoid) #:dtypes '(float64)))
