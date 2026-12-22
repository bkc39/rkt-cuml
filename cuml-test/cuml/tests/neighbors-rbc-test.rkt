#lang racket/base

(require (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-result-fit-method)
         (only-in racket/list append* take)
         (only-in racket/match match match-define)
         (only-in rackunit check-equal? check-true)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" gamma unit-roundoff)
         (only-in "private/linear-data.rkt" law-case)
         (only-in "private/neighbors-data.rkt"
                  clustered-rows
                  grid-rows
                  haversine-rows
                  seeded
                  uniform-rows)
         (only-in "private/neighbors-oracle.rkt" check-rows exact-terms tie-equal?))

(define n 400)

(define (duplicated-rows rows d)
  (append* (for/list ([row (in-list (uniform-rows (quotient rows 4) d))])
             (list row row row row))))

(define kinds
  `((uniform ,uniform-rows) (grid ,grid-rows)
                            (clustered ,clustered-rows)
                            (duplicates ,duplicated-rows)))

(define (rows-of make d seed)
  (define all (seeded seed (lambda () (make (+ n 40) d))))
  (values (take all n) (list-tail all n)))

(define (searched X Q k #:algorithm algorithm #:metric [metric 'euclidean] #:dtype [dt 'float32])
  (define r
    (nearest-neighbors-fit (list*->device-matrix X #:dtype dt)
                           #:algorithm algorithm
                           #:metric metric
                           #:n-neighbors k))
  (define-values (D I) (nearest-neighbors-kneighbors r (and Q (list*->device-matrix Q #:dtype dt))))
  (values (device-matrix->list* D) (device-matrix->list* I)))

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
         [kind (in-list kinds)]
         [seed (in-value (+ 60 d))])
    (match-define (list name make) kind)
    (define-values (X Q) (rows-of make d seed))
    (law-case (format "rbc ~a ~ad" name d)
      (for ([k (in-list '(1 7 20))])
        (define-values (D I) (searched X Q k #:algorithm 'rbc))
        (check-rows 'euclidean (exact-terms 'euclidean X Q) D I k #:name (format "k ~a" k))
        (check-equal? (value-violations X Q D I d) '()))
      (define-values (D₀ I₀) (searched X #f 19 #:algorithm 'rbc))
      (check-rows 'euclidean (exact-terms 'euclidean X X) D₀ I₀ 19 #:self #t #:name "self"))))

(test-gpu "rbc under haversine repeats a brute fit's distances bitwise"
  (define all (seeded 71 (lambda () (haversine-rows (+ n 40)))))
  (define-values (X Q) (values (take all n) (list-tail all n)))
  (for* ([k (in-list '(1 7 20))]
         [query (in-list (list Q #f))]
         #:unless (and (not query) (= k 20)))
    (define-values (D I) (searched X query k #:algorithm 'rbc #:metric 'haversine))
    (define-values (D* I*) (searched X query k #:algorithm 'brute #:metric 'haversine))
    (check-equal? D D* (format "k ~a" k))
    (check-true (tie-equal? D I D* I*))))

(test-gpu "rbc past ⌊√n⌋ searches brute force: a brute fit's output bitwise"
  (for ([metric (in-list '(euclidean haversine))])
    (define X
      (if (eq? metric 'haversine)
          (seeded 72 (lambda () (haversine-rows n)))
          (seeded 73 (lambda () (uniform-rows n 3)))))
    (define Q (take X 30))
    (for ([case (in-list `((,Q 21) (#f 20)))])
      (match-define (list query k) case)
      (define-values (D I) (searched X query k #:algorithm 'rbc #:metric metric))
      (define-values (D* I*) (searched X query k #:algorithm 'brute #:metric metric))
      (check-equal? (list D I) (list D* I*) (format "~a k ~a" metric k)))))

(test-gpu "rbc on float64 rows is rbc on their float32 rounding, bitwise"
  (define X
    (seeded 74
            (lambda () (map (lambda (row) (map (lambda (v) (+ v 1e-9)) row)) (uniform-rows 300 2)))))
  (define Q (take X 20))
  (for ([query (in-list (list Q #f))])
    (define-values (D I) (searched X query 7 #:algorithm 'rbc #:dtype 'float64))
    (define-values (D* I*) (searched X query 7 #:algorithm 'rbc))
    (check-equal? (list D I) (list D* I*))))

(test-gpu "'auto picks rbc on 2 or 3 columns under euclidean or haversine when k² ≤ n"
  (define (method-of d k #:metric [metric 'euclidean] #:p [p 2] #:rows [rows 100])
    (nearest-neighbors-result-fit-method
     (nearest-neighbors-fit (list*->device-matrix (seeded 75 (lambda () (uniform-rows rows d)))
                                                  #:dtype 'float32)
                            #:n-neighbors k
                            #:metric metric
                            #:p p)))
  (check-equal? (method-of 2 10) 'rbc)
  (check-equal? (method-of 2 11) 'brute)
  (check-equal? (method-of 3 10) 'rbc)
  (check-equal? (method-of 1 10) 'brute)
  (check-equal? (method-of 4 10) 'brute)
  (check-equal? (method-of 2 10 #:metric 'haversine) 'rbc)
  (check-equal? (method-of 2 10 #:metric 'minkowski) 'rbc)
  (check-equal? (method-of 2 10 #:metric 'minkowski #:p 3) 'brute)
  (check-equal? (method-of 2 10 #:metric 'sqeuclidean) 'brute))
