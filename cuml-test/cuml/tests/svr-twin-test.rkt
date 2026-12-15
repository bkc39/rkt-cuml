#lang racket/base

(require (only-in cuml/svm svr-params)
         (only-in rackunit check-equal?)
         (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svr-twin-data.rkt" svr-twin-params))

(test-twin "the hyperparameters are Python cuML's, with max-iter #f for its -1"
  (define theirs (svr-twin-params #:unbound '()))
  (check-equal? (hash-ref theirs 'max-iter) -1)
  (check-equal? (hash-set theirs 'max-iter #f) (svr-params)))
