#lang racket/base

(require (only-in rackunit test-case)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svr-data.rkt" svr-case-dtype svr-case-name svr-kkt-cases)
         (only-in "private/svr-oracle.rkt" check-svr-kkt))

(test-gpu "the epsilon-SVR KKT law on the float64 grid"
  (for ([c (in-list (svr-kkt-cases))]
        #:when (eq? (svr-case-dtype c) 'float64))
    (test-case (svr-case-name c)
      (check-svr-kkt c))))
