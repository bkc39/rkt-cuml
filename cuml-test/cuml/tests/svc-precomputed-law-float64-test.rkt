#lang racket/base

(require (only-in "private/svm-data.rkt" precomputed-cases)
         (only-in "private/svm-oracle.rkt" cases-of check-cases check-kkt test-gpu-part))

(test-gpu-part "the KKT law on float64 kernel matrices, the matrix as given"
               #:part 1
               #:of 2
               (check-cases (cases-of (precomputed-cases) #:dtypes '(float64)) check-kkt))

(test-gpu-part "the KKT law on float64 kernel matrices, the matrix as given"
               #:part 2
               #:of 2
               (check-cases (cases-of (precomputed-cases) #:dtypes '(float64)) check-kkt))
