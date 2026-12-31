#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" seeded)
         (only-in "private/linear-data.rkt" law-case)
         (only-in "private/neighbors-calls.rkt" fit-search)
         (only-in "private/neighbors-data.rkt" uniform-rows)
         (only-in "private/neighbors-oracle.rkt" check-rows exact-terms))

(define n 400)
(define self-k (sub1 (integer-sqrt n)))

(define (searched X Q k)
  (fit-search X
              Q
              `((#:algorithm . rbc) (#:metric . euclidean) (#:n-neighbors . ,k))
              #:dtype 'float32))

(test-gpu "rbc fits on rows with more landmarks than distinct values satisfy the set law"
  (for* ([d (in-list '(1 2 3))]
         [distinct (in-list '(4 8))])
    (define pool (seeded (+ 80 d distinct) (lambda () (uniform-rows distinct d))))
    (define X
      (for/list ([_ (in-range n)]
                 [row (in-cycle (in-list pool))])
        row))
    (law-case (format "rbc ~a distinct ~ad" distinct d)
      (define-values (D I) (searched X pool 7))
      (check-rows 'euclidean (exact-terms 'euclidean X pool) D I 7 #:name "query")
      (define-values (D₀ I₀) (searched X #f self-k))
      (check-rows 'euclidean (exact-terms 'euclidean X X) D₀ I₀ self-k #:self #t #:name "self"))))
