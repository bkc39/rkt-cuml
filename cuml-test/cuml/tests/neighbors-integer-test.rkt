#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-oracle.rkt" check-integer))

(test-gpu "integer rows search exactly"
  (check-integer))
