#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svm-data.rkt" svr-kkt-cases)
         (only-in "private/svm-oracle.rkt" check-referee))

(test-gpu "float64 linear predictions lie within the exact referee's bound"
  (check-referee (svr-kkt-cases) '(linear) #:dtypes '(float64)))
