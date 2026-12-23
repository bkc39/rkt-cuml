#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svm-multiclass.rkt" check-referees))

(test-gpu "the float64 multiclass decision is the vote of the binary decisions, or each class's own"
  (check-referees 'float64))
