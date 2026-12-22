#lang racket/base

(require (only-in "private/svm-data.rkt" precomputed-cases svr-precomputed-cases)
         (only-in "private/svm-oracle.rkt" check-referee test-gpu-part))

(test-gpu-part "decisions on kernel rows lie within the exact referee's bound"
               #:part 4
               #:of 4
               (check-referee (append (precomputed-cases) (svr-precomputed-cases)) '(precomputed)))
