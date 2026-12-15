#lang racket/base

(require (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svm-data.rkt" kernels)
         (only-in "private/svm-twin-data.rkt" check-cuml-twins sklearn-trials trial twin-gammas)
         (only-in "private/svr-twin-data.rkt" check-svr-sklearn-twins diabetes-fixture svr-twin))

(define patients (diabetes-fixture))

(test-twin "standardised diabetes: T1, T2 against Python cuML"
  (check-cuml-twins svr-twin
                  (for*/list ([dt (in-list dtypes)]
                                    [kernel (in-list kernels)]
                                    [gamma (in-list twin-gammas)])
                          (trial patients dt kernel gamma))))

(test-twin "standardised diabetes: S1, S2 against sklearn"
  (check-svr-sklearn-twins (for*/list ([dt (in-list dtypes)]
                                       [t (in-list (sklearn-trials patients dt))])
                             t)))
