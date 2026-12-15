#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-determinism-data.rkt" check-determinism))

(test-gpu "distances repeat bitwise in and across processes, indices up to ties"
  (check-determinism))
