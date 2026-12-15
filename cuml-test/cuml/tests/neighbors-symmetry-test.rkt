#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-oracle.rkt" check-symmetry check-translation))

(test-gpu "D(x, y) and D(y, x) agree within the bound, bitwise where the kernel is symmetric"
  (check-symmetry))

(test-gpu "an exact shift keeps the elementwise distances and moves L2 within R1"
  (check-translation))
