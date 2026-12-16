#lang racket/base

(require (only-in racket/list first)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svm-twin-data.rkt" check-cuml-twins precomputed-trials)
         (only-in "private/svr-twin-data.rkt"
                  check-svr-sklearn-twins
                  diabetes-fixture
                  svr-twin
                  svr-twin-fixtures))

(define (trials)
  (for*/list ([fx (in-list (list (first (svr-twin-fixtures)) (diabetes-fixture)))]
              [dt (in-list dtypes)]
              [t (in-list (precomputed-trials fx dt))])
    t))

(test-twin "T1: precomputed svr fits are Python cuML's, bit for bit"
  (check-cuml-twins svr-twin (trials)))

(test-twin "S1, S2: precomputed predictions are near sklearn's; the supports differ only on the tube"
  (check-svr-sklearn-twins (trials)))
