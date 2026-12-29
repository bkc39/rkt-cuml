#lang racket/base

(require (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-radius-neighbors-graph
                  nearest-neighbors-result-n-samples-fit)
         (only-in rackunit check-equal?)
         (only-in "private/common-data.rkt" seeded)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/neighbors-data.rkt" uniform-rows)
         (only-in "private/process-memory.rkt"
                  baseline-sample
                  pool-sample
                  sample-used
                  test-process-memory))

(test-process-memory "a graph of more than 2^31 - 1 entries is refused, and the pool returns to its level"
  (define X (on-matrix (seeded 3 (lambda () (uniform-rows 46342 2))) 'float32))
  (define r (nearest-neighbors-fit X #:algorithm 'brute))
  (define before (sample-used (baseline-sample)))
  (check-cuml-error
   'logic
   (string-append "nearest-neighbors-radius-neighbors-graph: radius: the graph would hold 2147534622 "
                  "entries, more than 2147483647; lower #:radius")
   (lambda () (nearest-neighbors-radius-neighbors-graph r #:radius 2)))
  (check-equal? (sample-used (pool-sample)) before)
  (check-equal? (nearest-neighbors-result-n-samples-fit r) 46342))
