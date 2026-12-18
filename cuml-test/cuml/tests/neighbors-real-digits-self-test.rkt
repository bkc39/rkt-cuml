#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-digits.rkt" digits)
         (only-in "private/neighbors-laws.rkt" check-digits-self))

(test-gpu "digits self mode: S1 and S2 on all 1797 rows"
  (check-digits-self (digits)))
