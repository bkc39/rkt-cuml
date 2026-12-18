#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svm-multiclass.rkt" check-gram-pairs check-subfits))

(test-gpu "each float32 binary fit is the binary fit of its rows, bit for bit"
  (check-subfits 'float32 #:part 1 #:of 1))

(test-gpu "a precomputed linear float32 Gram fits each pair as the linear kernel does"
  (check-gram-pairs 'float32))
