#lang racket/base

(require (only-in "private/svm-data.rkt" svr-kkt-cases)
         (only-in "private/svm-oracle.rkt" check-referee test-gpu-part))

(test-gpu-part "float32 poly predictions lie within the exact referee's bound"
               #:part 2
               #:of 4
               (check-referee (svr-kkt-cases) '(poly) #:dtypes '(float32)))
