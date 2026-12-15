#lang racket/base

(require (only-in racket/match match-define struct*)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svm-data.rkt" kernels)
         (only-in "private/svm-twin-data.rkt" fixture trial twin-gammas)
         (only-in "private/svr-data.rkt" svr-case)
         (only-in "private/svr-oracle.rkt" check-svr-kkt)
         (only-in "private/svr-twin-data.rkt"
                  check-svr-cuml-twins
                  check-svr-sklearn-twins
                  diabetes-fixture
                  svr-sklearn-trials))

(define patients (diabetes-fixture))

(test-gpu "standardised diabetes: the epsilon-SVR KKT law holds for rbf and linear"
  (match-define (struct* fixture ([rows rows] [labels ys])) patients)
  (for* ([dt (in-list dtypes)]
         [kernel (in-list '(linear rbf))])
    (check-svr-kkt
     (svr-case (format "diabetes ~a ~a" dt kernel) rows ys #f 1 1/10 kernel dt 'scale))))

(test-twin "standardised diabetes: T1, T2 against Python cuML"
  (check-svr-cuml-twins (for*/list ([dt (in-list dtypes)]
                                    [kernel (in-list kernels)]
                                    [gamma (in-list twin-gammas)])
                          (trial patients dt kernel gamma))))

(test-twin "standardised diabetes: S1, S2 against sklearn"
  (check-svr-sklearn-twins (for*/list ([dt (in-list dtypes)]
                                       [t (in-list (svr-sklearn-trials patients dt))])
                             t)))
