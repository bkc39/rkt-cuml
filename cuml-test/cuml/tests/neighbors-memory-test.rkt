#lang racket/base

(require (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-kneighbors-graph)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/neighbors-data.rkt" seeded uniform-rows)
         (only-in "private/process-memory.rkt" test-fit-memory))

(define (setup)
  (define X (on-matrix (seeded 4 (lambda () (uniform-rows 2000 16))) 'float32))
  (define Q (on-matrix (seeded 5 (lambda () (uniform-rows 200 16))) 'float64))
  (define zero-row (on-matrix (cons (build-list 16 (lambda (_) 0.0)) (uniform-rows 3 16)) 'float32))
  (define fitted (nearest-neighbors-fit X #:metric 'cosine))
  (values (lambda ()
            (define r (nearest-neighbors-fit X #:metric 'cosine))
            (nearest-neighbors-kneighbors r Q #:n-neighbors 10)
            (nearest-neighbors-kneighbors r #:n-neighbors 10)
            (nearest-neighbors-kneighbors-graph r Q #:n-neighbors 10 #:mode 'distance))
          (list (list #rx"^nearest-neighbors-fit: X: row 0: expected a squared norm of at least"
                      (lambda () (nearest-neighbors-fit zero-row #:metric 'cosine)))
                (list #rx"^nearest-neighbors-kneighbors: X: row 0: expected a squared norm"
                      (lambda () (nearest-neighbors-kneighbors fitted zero-row)))
                (list #rx"^nearest-neighbors-kneighbors-graph: X: row 0: expected a squared norm"
                      (lambda () (nearest-neighbors-kneighbors-graph fitted zero-row))))))

(define buffers-per-round 8)

(test-fit-memory "nearest-neighbors"
                 #:rounds 100
                 #:sample-every 10
                 #:setup setup
                 #:buffers-per-round buffers-per-round
                 #:buffers-per-refusal 0)
