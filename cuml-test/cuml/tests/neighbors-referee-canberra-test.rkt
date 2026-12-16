#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-data.rkt" ncase-d referee-cases)
         (only-in "private/neighbors-oracle.rkt" check-referee))

(test-gpu "the canberra searches are within ε of the exact top k, below 64 columns"
  (check-referee '(canberra)
                 #:cases (filter (lambda (c) (< (ncase-d c) 64)) (referee-cases))))
