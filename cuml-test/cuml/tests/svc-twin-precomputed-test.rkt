#lang racket/base

(require (only-in racket/list first)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svm-twin-data.rkt"
                  breast-cancer
                  check-cuml-twins
                  check-sklearn-twins
                  precomputed-trials
                  separable-blobs
                  svc-twin
                  twin-fixtures))

(define (trials-of fixtures)
  (for*/list ([fx (in-list fixtures)]
              [dt (in-list dtypes)]
              [t (in-list (precomputed-trials fx dt))])
    t))

(test-twin "T1: precomputed fits are Python cuML's, bit for bit"
  (check-cuml-twins svc-twin (trials-of (list (first (twin-fixtures)) (breast-cancer)))))

(test-twin "S1, S2: precomputed decisions are near sklearn's, labels equal off the boundary"
  (check-sklearn-twins (trials-of (list (first (twin-fixtures)) (breast-cancer)))))

(test-twin "S3: on separable blobs the labels are sklearn's; the supports differ only on the margin"
  (check-sklearn-twins (trials-of (list (separable-blobs))) #:separable? #t))
