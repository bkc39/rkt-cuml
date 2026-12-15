#lang racket/base

(require (only-in "private/svm-oracle.rkt" test-gpu-part)
         (only-in "private/svr-oracle.rkt" check-svr-weighted-kkt))

(test-gpu-part "the KKT law holds with C_i = C·w_i on the float64 grid"
               #:part 1
               #:of 2
               (check-svr-weighted-kkt 'float64))
