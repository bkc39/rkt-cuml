#lang racket/base

(require (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svm-multiclass-twin.rkt"
                  check-sklearn-multiclass
                  multiclass-decision-bounds))

(test-twin "multiclass labels with a class-weight hash agree with scikit-learn's SVC"
  (for ([kernel (in-list '(linear poly rbf))])
    (check-sklearn-multiclass kernel
                              #:bounds multiclass-decision-bounds
                              #:class-weights (list (hash 0 0.5 2 3.0))
                              #:least '(98/100 . 98/100))))
