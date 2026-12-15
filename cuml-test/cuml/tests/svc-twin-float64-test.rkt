#lang racket/base

(require (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svm-data.rkt" kernels)
         (only-in "private/svm-twin-data.rkt"
                  check-cuml-twins
                  svc-twin
                  trial
                  twin-fixtures
                  twin-gammas))

(test-twin "float64 fits are Python cuML's, bit for bit"
  (check-cuml-twins svc-twin
                    (for*/list ([fx (in-list (twin-fixtures))]
                                [kernel (in-list kernels)]
                                [gamma (in-list twin-gammas)])
                      (trial fx 'float64 kernel gamma))))
