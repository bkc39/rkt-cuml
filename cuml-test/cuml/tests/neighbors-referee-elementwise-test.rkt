#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-oracle.rkt" check-referee))

(test-gpu "the elementwise searches are within ε of the exact top k"
  (check-referee '(manhattan chebyshev minkowski canberra)))
