#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svr-oracle.rkt" check-svr-referee))

(test-gpu "float64 linear predictions lie within the exact referee's bound"
  (check-svr-referee '(linear) #:dtypes '(float64)))
