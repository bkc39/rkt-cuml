#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-radius-referee.rkt" check-referee-columns))

(test-gpu "the radius graph on 2 columns equals the float32 referee bitwise: indptr, ascending indices, data"
  (check-referee-columns 2))
