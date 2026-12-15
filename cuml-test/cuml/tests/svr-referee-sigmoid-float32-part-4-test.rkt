#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svr-oracle.rkt" check-svr-referee))

(test-gpu "float32 sigmoid predictions lie within the exact referee's bound, part 4 of 5"
  (check-svr-referee '(sigmoid) #:dtypes '(float32) #:part '(5 . 3)))
