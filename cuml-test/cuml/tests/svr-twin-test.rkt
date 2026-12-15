#lang racket/base

(require (only-in cuml/svm svr-params)
         (only-in rackunit check-equal?)
         (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svm-twin-data.rkt" twin-params)
         (only-in "private/svr-twin-data.rkt" svr-twin))

(test-twin "the hyperparameters are Python cuML's, with max-iter #f for its -1"
  (define theirs (twin-params svr-twin #:unbound '()))
  (check-equal? (hash-ref theirs 'max-iter) -1)
  (check-equal? (hash-set theirs 'max-iter #f) (svr-params)))
