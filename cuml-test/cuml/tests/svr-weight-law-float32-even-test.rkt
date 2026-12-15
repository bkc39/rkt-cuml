#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svr-oracle.rkt" check-svr-weighted-kkt))

(test-gpu "the KKT law holds with C_i = C·w_i on the float32 grid, even cases"
  (check-svr-weighted-kkt 'float32 #:part '(2 . 0)))
