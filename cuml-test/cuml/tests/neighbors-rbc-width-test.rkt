#lang racket/base

(require (only-in cuml/neighbors nearest-neighbors-fit nearest-neighbors-kneighbors)
         (only-in racket/list take)
         (only-in rackunit check-equal? check-true)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-data.rkt" seeded uniform-rows)
         (only-in "private/neighbors-oracle.rkt" tie-equal?))

(define n (* 1025 1025))

(define (expanded-l2-bound q x)
  (* 20 (expt 2.0 -24) (for/sum ([v (in-sequences q x)]) (* v v))))

(define (expanded-l2-violations X Q D I)
  (for*/list ([(D-row I-row q) (in-parallel D I Q)]
              [(dist j) (in-parallel D-row I-row)]
              [x (in-value (vector-ref X j))]
              [exact (in-value (for/sum ([a (in-list q)] [b (in-list x)]) (expt (- a b) 2)))]
              #:unless (<= (abs (- (* dist dist) exact)) (expanded-l2-bound q x)))
    (list j dist exact)))

(test-gpu "rbc serves k 1024 past ⌊√n⌋ ≥ 1025 and searches k 1025 by brute force"
  (define rows (seeded 76 (lambda () (uniform-rows (+ n 20) 2))))
  (define Q (list-tail rows n))
  (define X (take rows n))
  (define X-matrix (list*->device-matrix X #:dtype 'float32))
  (define Q-matrix (list*->device-matrix Q #:dtype 'float32))
  (define rbc (nearest-neighbors-fit X-matrix #:algorithm 'rbc))
  (define brute (nearest-neighbors-fit X-matrix #:algorithm 'brute))
  (define (searched r k)
    (define-values (D I) (nearest-neighbors-kneighbors r Q-matrix #:n-neighbors k))
    (values (device-matrix->list* D) (device-matrix->list* I)))
  (define-values (D I) (searched rbc 1024))
  (check-true (for*/and ([row (in-list I)]
                         [j (in-list row)])
                (< -1 j n)))
  (check-equal? (expanded-l2-violations (list->vector X) Q D I) '())
  (define-values (D₊ I₊) (searched rbc 1025))
  (define-values (D* I*) (searched brute 1025))
  (check-equal? D₊ D*)
  (check-true (tie-equal? D₊ I₊ D* I*)))
