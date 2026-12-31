#lang racket/base

(require (only-in cuml/neighbors nearest-neighbors-fit nearest-neighbors-kneighbors)
         (only-in racket/list last split-at)
         (only-in racket/math sqr)
         (only-in rackunit check-equal? check-true)
         (only-in raft device-matrix->list*)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" seeded)
         (only-in "private/neighbors-calls.rkt" on)
         (only-in "private/neighbors-data.rkt" uniform-rows)
         (only-in "private/neighbors-oracle.rkt"
                  distance-violations
                  exact-row
                  expanded-l2-bound
                  tie-equal?))

(define most-width 1024)
(define n (sqr (add1 most-width)))

(define (outside-violations I)
  (for*/list ([row (in-list I)]
              [j (in-list row)]
              #:unless (< -1 j n))
    j))

(define (kth-near? rows q D-row I-row D*-row I*-row)
  (define (squared-last distances)
    (sqr (inexact->exact (last distances))))
  (define exact-q (exact-row q))
  (<= (abs (- (squared-last D-row) (squared-last D*-row)))
      (+ (expanded-l2-bound exact-q (vector-ref rows (last I-row)))
         (expanded-l2-bound exact-q (vector-ref rows (last I*-row))))))

(define (kth-violations X Q D I D* I*)
  (define rows
    (for/vector ([row (in-list X)])
      (exact-row row)))
  (for/list ([q (in-list Q)]
             [D-row (in-list D)]
             [I-row (in-list I)]
             [D*-row (in-list D*)]
             [I*-row (in-list I*)]
             [i (in-naturals)]
             #:unless (kth-near? rows q D-row I-row D*-row I*-row))
    (list i (last D-row) (last D*-row))))

(test-gpu "rbc serves k 1024 past ⌊√n⌋ ≥ 1025 and searches k 1025 by brute force"
  (define-values (X Q) (split-at (seeded 76 (lambda () (uniform-rows (+ n 20) 2))) n))
  (define X-matrix (on X 'float32))
  (define Q-matrix (on Q 'float32))
  (define rbc (nearest-neighbors-fit X-matrix #:algorithm 'rbc))
  (define brute (nearest-neighbors-fit X-matrix #:algorithm 'brute))
  (define (searched r k)
    (define-values (D I) (nearest-neighbors-kneighbors r Q-matrix #:n-neighbors k))
    (values (device-matrix->list* D) (device-matrix->list* I)))
  (define-values (D I) (searched rbc most-width))
  (check-equal? (outside-violations I) '())
  (check-equal? (distance-violations X Q D I #:form 'expanded) '())
  (define-values (D-brute I-brute) (searched brute most-width))
  (check-equal? (kth-violations X Q D I D-brute I-brute) '())
  (define-values (D-wide I-wide) (searched rbc (add1 most-width)))
  (define-values (D-wide-brute I-wide-brute) (searched brute (add1 most-width)))
  (check-equal? D-wide D-wide-brute)
  (check-true (tie-equal? D-wide I-wide D-wide-brute I-wide-brute)))
