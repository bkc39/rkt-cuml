#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svr-oracle.rkt" check-svr-law))

(test-gpu "the epsilon-SVR KKT law on the float32 grid at epsilon 1/10, part 2 of 2"
  (check-svr-law 'float32 1/10 #:part '(2 . 1)))
