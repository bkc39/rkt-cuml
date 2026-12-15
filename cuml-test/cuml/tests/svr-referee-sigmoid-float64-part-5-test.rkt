#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svr-oracle.rkt" check-svr-referee))

(test-gpu "float64 sigmoid predictions lie within the exact referee's bound, part 5 of 5"
  (check-svr-referee '(sigmoid) #:dtypes '(float64) #:part '(5 . 4)))
