#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svr-oracle.rkt" check-svr-referee))

(test-gpu "float32 poly predictions lie within the exact referee's bound, part 2 of 4"
  (check-svr-referee '(poly) #:dtypes '(float32) #:part '(4 . 1)))
