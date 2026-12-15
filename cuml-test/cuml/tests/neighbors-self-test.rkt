#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-oracle.rkt" check-self))

(test-gpu "self-mode searches leave each row out and are the k nearest of the rest"
  (check-self))
