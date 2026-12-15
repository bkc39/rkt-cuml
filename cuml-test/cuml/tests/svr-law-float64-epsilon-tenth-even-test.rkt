#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svr-oracle.rkt" check-svr-law))

(test-gpu "the epsilon-SVR KKT law on the float64 grid at epsilon 1/10, even cases"
  (check-svr-law 'float64 1/10 #:part '(2 . 0)))
