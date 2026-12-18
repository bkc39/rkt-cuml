#lang racket/base

(require (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svm-multiclass-twin.rkt"
                  check-sklearn-multiclass
                  multiclass-decision-bounds))

(test-twin "labels agree with scikit-learn's SVC"
  (for ([kernel (in-list '(linear poly rbf))])
    (check-sklearn-multiclass kernel
                              #:bounds multiclass-decision-bounds
                              #:class-weights '(#f)
                              #:least '(95/100 . 99/100))))
