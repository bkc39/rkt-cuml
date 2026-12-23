#lang racket/base

(require (only-in "private/svm-data.rkt" kkt-cases)
         (only-in "private/svm-oracle.rkt" check-referee test-gpu-part))

(test-gpu-part "the float32 rbf decisions are within B of the exact decision"
               #:part 2
               #:of 2
               (check-referee (kkt-cases) '(rbf) #:dtypes '(float32)))
