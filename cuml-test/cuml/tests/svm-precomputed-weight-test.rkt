#lang racket/base

(require (only-in racket/list make-list)
         (only-in rackunit check-equal? test-case)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/linear-data.rkt" law-case)
         (only-in "private/svm-data.rkt"
                  case-fit
                  precomputed-weighted-cases
                  result->svm-fit
                  svm-case-name
                  svm-case-y
                  with-weights)
         (only-in "private/svm-oracle.rkt" cases-of check-cases check-kkt))

(test-gpu "W1: the KKT law holds with C_i = C·w_i on kernel matrices"
  (check-cases (precomputed-weighted-cases) check-kkt))

(test-gpu "W4: all weights 1 is no weights, bit for bit"
  (for ([c (in-list (cases-of (precomputed-weighted-cases) #:sources '(rbf)))])
    (test-case (svm-case-name c)
      (define ones (make-list (length (svm-case-y c)) 1))
      (law-case "W4"
        (check-equal? (result->svm-fit (case-fit (with-weights c ones)))
                      (result->svm-fit (case-fit (with-weights c #f))))))))
