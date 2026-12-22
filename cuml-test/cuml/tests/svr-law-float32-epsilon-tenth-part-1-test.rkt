#lang racket/base

(require (only-in "private/svm-oracle.rkt" test-gpu-part)
         (only-in "private/svr-oracle.rkt" check-svr-law))

(test-gpu-part "the epsilon-SVR KKT law on the float32 grid at epsilon 1/10"
               #:part 1
               #:of 3
               (check-svr-law 'float32 1/10))
