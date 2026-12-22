#lang racket/base

(require (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svm-multiclass-twin.rkt" check-multiclass-twins multiclass-trials))

(test-twin "float64 linear and precomputed multiclass fits are Python cuML's, bit for bit"
  (check-multiclass-twins (multiclass-trials 'float64 '(linear))))
