#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-oracle.rkt" check-permutation))

(test-gpu "permuting the fitted rows permutes the indices and keeps the distances"
  (check-permutation))
