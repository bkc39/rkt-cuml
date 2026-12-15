#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svr-oracle.rkt" check-svr-referee))

(test-gpu "float64 rbf predictions lie within the exact referee's bound, part 6 of 7"
  (check-svr-referee '(rbf) #:dtypes '(float64) #:part '(7 . 5)))
