#lang racket/base

(require (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svm-data.rkt" kernels)
         (only-in "private/svm-twin-data.rkt" check-cuml-twins trial twin-gammas)
         (only-in "private/svr-twin-data.rkt" svr-twin svr-twin-fixtures))

(test-twin "float64 svr fits are Python cuML's, bit for bit"
  (check-cuml-twins svr-twin
                  (for*/list ([fx (in-list (svr-twin-fixtures))]
                                    [kernel (in-list kernels)]
                                    [gamma (in-list twin-gammas)])
                          (trial fx 'float64 kernel gamma))))
