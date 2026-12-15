#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-laws.rkt" check-float64))

(test-gpu "float64 rows search as their float32 rounding"
  (check-float64))
