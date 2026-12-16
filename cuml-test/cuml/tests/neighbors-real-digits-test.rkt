#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-digits.rkt" digits queries)
         (only-in "private/neighbors-laws.rkt" check-digits-integer check-digits-self-all))

(test-gpu "digits are integer: Z, and S4 on the first 60 rows"
  (check-digits-integer (digits) (queries))
  (check-digits-self-all (digits)))
