#lang racket/base

(require (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-kneighbors-graph
                  nearest-neighbors-radius-neighbors-graph)
         (only-in "private/common-data.rkt" seeded)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/neighbors-data.rkt" uniform-rows)
         (only-in "private/process-memory.rkt" test-fit-memory))

(define (setup)
  (define X (on-matrix (seeded 4 (lambda () (uniform-rows 2000 16))) 'float32))
  (define Q (on-matrix (seeded 5 (lambda () (uniform-rows 200 16))) 'float64))
  (define zero-row (on-matrix (cons (build-list 16 (lambda (_) 0.0)) (uniform-rows 3 16)) 'float32))
  (define fitted (nearest-neighbors-fit X #:metric 'cosine))
  (define X2 (on-matrix (seeded 6 (lambda () (uniform-rows 2000 2))) 'float32))
  (define Q2 (on-matrix (seeded 7 (lambda () (uniform-rows 200 2))) 'float64))
  (define brute (nearest-neighbors-fit X2 #:algorithm 'brute #:radius 0.05))
  (define rbc (nearest-neighbors-fit X2 #:algorithm 'rbc))
  (values (lambda ()
            (define r (nearest-neighbors-fit X #:metric 'cosine))
            (nearest-neighbors-kneighbors r Q #:n-neighbors 10)
            (nearest-neighbors-kneighbors r #:n-neighbors 10)
            (nearest-neighbors-kneighbors-graph r Q #:n-neighbors 10 #:mode 'distance)
            (nearest-neighbors-radius-neighbors-graph brute Q2 #:mode 'distance)
            (nearest-neighbors-radius-neighbors-graph rbc #:radius 0.05))
          (list (list #rx"^nearest-neighbors-fit: X: row 0: expected a squared norm of at least"
                      (lambda () (nearest-neighbors-fit zero-row #:metric 'cosine)))
                (list #rx"^nearest-neighbors-kneighbors: X: row 0: expected a squared norm"
                      (lambda () (nearest-neighbors-kneighbors fitted zero-row)))
                (list #rx"^nearest-neighbors-kneighbors-graph: X: row 0: expected a squared norm"
                      (lambda () (nearest-neighbors-kneighbors-graph fitted zero-row)))
                (list #rx"^nearest-neighbors-radius-neighbors-graph: metric: the radius graph"
                      (lambda () (nearest-neighbors-radius-neighbors-graph fitted)))
                (list #rx"^nearest-neighbors-radius-neighbors-graph: radius: 3.1e\\+09 plus"
                      (lambda () (nearest-neighbors-radius-neighbors-graph brute Q2 #:radius 3.1e9)))
                (list #rx"^nearest-neighbors-radius-neighbors-graph: radius: 3.1e\\+09 plus"
                      (lambda () (nearest-neighbors-radius-neighbors-graph rbc #:radius 3.1e9))))))

(define buffers-per-round 14)

(test-fit-memory "nearest-neighbors"
                 #:rounds 100
                 #:sample-every 10
                 #:setup setup
                 #:buffers-per-round buffers-per-round
                 #:buffers-per-refusal 0)
