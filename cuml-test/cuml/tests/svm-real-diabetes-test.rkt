#lang racket/base

(require (only-in racket/match match-define struct*)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/svm-data.rkt" svr-case)
         (only-in "private/svm-oracle.rkt" check-kkt)
         (only-in "private/svm-twin-data.rkt" fixture)
         (only-in "private/svr-twin-data.rkt" diabetes-fixture))

(define patients (diabetes-fixture))

(test-gpu "standardised diabetes: the epsilon-SVR KKT law holds for rbf and linear"
  (match-define (struct* fixture ([rows rows] [labels ys])) patients)
  (for* ([dt (in-list dtypes)]
         [kernel (in-list '(linear rbf))])
    (check-kkt
     (svr-case (format "diabetes ~a ~a" dt kernel) rows ys kernel dt))))
