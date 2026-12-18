#lang racket/base

(require (only-in "private/neighbors-digits.rkt" digits queries)
         (only-in "private/neighbors-twin-data.rkt" check-sklearn-twins twin)
         (only-in "private/python-env.rkt" test-twin))

(test-twin "digits against sklearn within ε"
  (check-sklearn-twins (for/list ([metric (in-list '(euclidean manhattan chebyshev cosine))])
                         (twin (format "digits ~a" metric) (digits) (queries) metric 2 10 'float64))))
