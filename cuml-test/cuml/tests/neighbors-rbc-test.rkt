#lang racket/base

(require (only-in cuml/neighbors nearest-neighbors-fit nearest-neighbors-result-fit-method)
         (only-in racket/function curry)
         (only-in racket/list take)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-true)
         (only-in raft list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" gamma unit-roundoff)
         (only-in "private/linear-data.rkt" law-case)
         (only-in "private/neighbors-calls.rkt" fit-search)
         (only-in "private/neighbors-data.rkt" kind-rows seeded uniform-rows)
         (only-in "private/neighbors-oracle.rkt" check-rows exact-terms tie-equal?))

(define n 400)

(define (rows-of kind d seed)
  (define all (seeded seed (lambda () (kind-rows kind (+ n 40) d))))
  (values (take all n) (list-tail all n)))

(define (searched X Q k #:algorithm algorithm #:metric [metric 'euclidean] #:dtype [dt 'float32])
  (fit-search X Q `((#:algorithm . ,algorithm) (#:metric . ,metric) (#:n-neighbors . ,k)) #:dtype dt))

(define (value-violations X Q D I d)
  (define γ (gamma (+ d 3) (inexact->exact (unit-roundoff 'float32))))
  (for*/list ([(D-row I-row q) (in-parallel D I Q)]
              [(dist j) (in-parallel D-row I-row)]
              [exact (in-value (sqrt (for/sum ([a (in-list q)] [b (in-list (list-ref X j))])
                                              (expt (- (inexact->exact a) (inexact->exact b)) 2))))]
              #:unless (<= (abs (- (inexact->exact dist) exact)) (* γ exact)))
    (list j dist exact)))

(test-gpu "rbc satisfies the set law and the direct-distance value law in 1, 2 and 3 columns"
  (for* ([d (in-list '(1 2 3))]
         [kind (in-list '(uniform grid clustered duplicates))]
         [seed (in-value (+ 60 d))])
    (define-values (X Q) (rows-of kind d seed))
    (law-case (format "rbc ~a ~ad" kind d)
      (for ([k (in-list '(1 7 20))])
        (define-values (D I) (searched X Q k #:algorithm 'rbc))
        (check-rows 'euclidean (exact-terms 'euclidean X Q) D I k #:name (format "k ~a" k))
        (check-equal? (value-violations X Q D I d) '()))
      (define-values (D₀ I₀) (searched X #f 19 #:algorithm 'rbc))
      (check-rows 'euclidean (exact-terms 'euclidean X X) D₀ I₀ 19 #:self #t #:name "self"))))

(test-gpu "rbc under haversine repeats a brute fit's distances bitwise"
  (define-values (X Q) (rows-of 'haversine 2 71))
  (for* ([k (in-list '(1 7 20))]
         [query (in-list (list Q #f))]
         #:unless (and (not query) (= k 20)))
    (define-values (D I) (searched X query k #:algorithm 'rbc #:metric 'haversine))
    (define-values (D* I*) (searched X query k #:algorithm 'brute #:metric 'haversine))
    (check-equal? D D* (format "k ~a" k))
    (check-true (tie-equal? D I D* I*))))

(test-gpu "rbc past ⌊√n⌋ searches brute force: a brute fit's output bitwise"
  (for ([row (in-list '((euclidean uniform 3 73) (haversine haversine 2 72)))])
    (match-define (list metric kind d seed) row)
    (define X (seeded seed (lambda () (kind-rows kind n d))))
    (for ([(query k) (in-parallel (list (take X 30) #f) '(21 20))])
      (define-values (D I) (searched X query k #:algorithm 'rbc #:metric metric))
      (define-values (D* I*) (searched X query k #:algorithm 'brute #:metric metric))
      (check-equal? (list D I) (list D* I*) (format "~a k ~a" metric k)))))

(test-gpu "rbc on float64 rows is rbc on their float32 rounding, bitwise"
  (define X (seeded 74 (lambda () (map (curry map (lambda (v) (+ v 1e-9))) (uniform-rows 300 2)))))
  (define Q (take X 20))
  (for ([query (in-list (list Q #f))])
    (define-values (D I) (searched X query 7 #:algorithm 'rbc #:dtype 'float64))
    (define-values (D* I*) (searched X query 7 #:algorithm 'rbc))
    (check-equal? (list D I) (list D* I*))))

(define auto-rows
  '((2 10 euclidean 2 rbc) (2 11 euclidean 2 brute)
                           (3 10 euclidean 2 rbc)
                           (1 10 euclidean 2 brute)
                           (4 10 euclidean 2 brute)
                           (2 10 haversine 2 rbc)
                           (2 10 minkowski 2 rbc)
                           (2 10 minkowski 3 brute)
                           (2 10 sqeuclidean 2 brute)))

(test-gpu "'auto picks rbc on 2 or 3 columns under euclidean or haversine when k² ≤ n"
  (for ([row (in-list auto-rows)])
    (match-define (list d k metric p method) row)
    (define r
      (nearest-neighbors-fit (list*->device-matrix (seeded 75 (lambda () (uniform-rows 100 d)))
                                                   #:dtype 'float32)
                             #:n-neighbors k
                             #:metric metric
                             #:p p))
    (check-equal? (nearest-neighbors-result-fit-method r) method (format "~a" row))))
