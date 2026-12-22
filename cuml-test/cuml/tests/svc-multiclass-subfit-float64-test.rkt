#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svm-multiclass.rkt" check-gram-pairs check-subfits))

(test-gpu "each float64 binary fit is the binary fit of its rows, bit for bit"
  (check-subfits 'float64 #:part 1 #:of 1))

(test-gpu "a precomputed linear float64 Gram fits each pair as the linear kernel does"
  (check-gram-pairs 'float64))
