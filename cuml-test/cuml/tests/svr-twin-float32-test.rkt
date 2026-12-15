#lang racket/base

(require (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svm-data.rkt" kernels)
         (only-in "private/svm-twin-data.rkt" trial twin-gammas)
         (only-in "private/svr-twin-data.rkt" check-svr-cuml-twins svr-twin-fixtures))

(test-twin "float32 svr fits are Python cuML's, bit for bit"
  (check-svr-cuml-twins (for*/list ([fx (in-list (svr-twin-fixtures))]
                                    [kernel (in-list kernels)]
                                    [gamma (in-list twin-gammas)])
                          (trial fx 'float32 kernel gamma))))
