#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svr-oracle.rkt" check-svr-law))

(test-gpu "the epsilon-SVR KKT law on the float64 grid at epsilon 1/10, part 1 of 3"
  (check-svr-law 'float64 1/10 #:part '(3 . 0)))
