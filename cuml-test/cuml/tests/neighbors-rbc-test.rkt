#lang racket/base

(require (only-in cuml/neighbors nearest-neighbors-fit nearest-neighbors-result-fit-method)
         (only-in racket/function curry)
         (only-in racket/list split-at take)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-true)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" seeded)
         (only-in "private/linear-data.rkt" law-case)
         (only-in "private/neighbors-calls.rkt" fit-search on)
         (only-in "private/neighbors-data.rkt" kind-rows uniform-rows)
         (only-in "private/neighbors-oracle.rkt"
                  check-rows
                  distance-violations
                  exact-terms
                  tie-equal?))

(define n 400)
(define root (integer-sqrt n))
(define self-k (sub1 root))

(define (rows-of kind d seed)
  (split-at (seeded seed (lambda () (kind-rows kind (+ n 40) d))) n))

(define (searched X Q k #:algorithm algorithm #:metric [metric 'euclidean] #:dtype [dt 'float32])
  (fit-search X Q `((#:algorithm . ,algorithm) (#:metric . ,metric) (#:n-neighbors . ,k)) #:dtype dt))

(test-gpu "rbc satisfies the set law and the direct-distance value law in 1, 2 and 3 columns"
  (for* ([d (in-list '(1 2 3))]
         [kind (in-list '(uniform grid clustered duplicates))]
         [seed (in-value (+ 60 d))])
    (define-values (X Q) (rows-of kind d seed))
    (law-case (format "rbc ~a ~ad" kind d)
      (for ([k (in-list (list 1 7 root))])
        (define-values (D I) (searched X Q k #:algorithm 'rbc))
        (check-rows 'euclidean (exact-terms 'euclidean X Q) D I k #:name (format "k ~a" k))
        (check-equal? (distance-violations X Q D I #:form 'direct) '()))
      (define-values (D₀ I₀) (searched X #f self-k #:algorithm 'rbc))
      (check-rows 'euclidean (exact-terms 'euclidean X X) D₀ I₀ self-k #:self #t #:name "self"))))

(test-gpu "rbc under haversine repeats a brute fit's distances bitwise"
  (define-values (X Q) (rows-of 'haversine 2 71))
  (for* ([k (in-list (list 1 7 root))]
         [query (in-list (list Q #f))]
         #:unless (and (not query) (= k root)))
    (define-values (D I) (searched X query k #:algorithm 'rbc #:metric 'haversine))
    (define-values (D* I*) (searched X query k #:algorithm 'brute #:metric 'haversine))
    (check-equal? D D* (format "k ~a" k))
    (check-true (tie-equal? D I D* I*))))

(test-gpu "rbc past ⌊√n⌋ searches brute force: a brute fit's output bitwise"
  (for ([row (in-list (list '(uniform 3 euclidean 73) '(haversine 2 haversine 72)))])
    (match-define (list kind d metric seed) row)
    (define X (seeded seed (lambda () (kind-rows kind n d))))
    (for ([(query k) (in-parallel (list (take X 30) #f) (list (add1 root) root))])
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
  (list '(2 10 euclidean 2 rbc)
        '(2 11 euclidean 2 brute)
        '(3 10 euclidean 2 rbc)
        '(1 10 euclidean 2 brute)
        '(4 10 euclidean 2 brute)
        '(2 10 haversine 2 rbc)
        '(2 10 minkowski 2 rbc)
        '(2 10 minkowski 3 brute)
        '(2 10 sqeuclidean 2 brute)))

(test-gpu "'auto picks rbc on 2 or 3 columns under euclidean or haversine when k² ≤ n"
  (for ([row (in-list auto-rows)])
    (match-define (list d k metric p method) row)
    (define r
      (nearest-neighbors-fit (on (seeded 75 (lambda () (uniform-rows 100 d))) 'float32)
                             #:n-neighbors k
                             #:metric metric
                             #:p p))
    (check-equal? (nearest-neighbors-result-fit-method r) method (format "~a" row))))
