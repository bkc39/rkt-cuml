#lang racket/base

(require (only-in "private/svm-data.rkt" svr-kkt-cases)
         (only-in "private/svm-oracle.rkt" check-referee test-gpu-part))

(test-gpu-part "float64 sigmoid predictions lie within the exact referee's bound"
               #:part 3
               #:of 5
               (check-referee (svr-kkt-cases) '(sigmoid) #:dtypes '(float64)))
