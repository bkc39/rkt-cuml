#lang racket/base

(require (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svm-twin-data.rkt" sklearn-trials)
         (only-in "private/svr-twin-data.rkt" check-svr-sklearn-twins svr-twin-fixtures))

(test-twin "float64 svr predictions are near sklearn's; the support sets differ only on the tube"
  (check-svr-sklearn-twins (for*/list ([fx (in-list (svr-twin-fixtures))]
                                       [t (in-list (sklearn-trials fx 'float64))])
                             t)))
