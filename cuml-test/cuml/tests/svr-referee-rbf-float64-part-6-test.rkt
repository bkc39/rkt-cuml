#lang racket/base

(require (only-in "private/svm-data.rkt" svr-kkt-cases)
         (only-in "private/svm-oracle.rkt" check-referee test-gpu-part))

(test-gpu-part "float64 rbf predictions lie within the exact referee's bound"
               #:part 6
               #:of 7
               (check-referee (svr-kkt-cases) '(rbf) #:dtypes '(float64)))
