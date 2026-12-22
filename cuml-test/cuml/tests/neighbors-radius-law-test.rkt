#lang racket/base

(require (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-radius-neighbors-graph)
         (only-in racket/list last shuffle split-at take)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft
                  csr-indices
                  csr-indptr
                  device-matrix->list*
                  dtype
                  list*->device-matrix
                  shape)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" float32-rows)
         (only-in "private/neighbors-data.rkt" grid-rows kind-rows seeded uniform-rows)
         (only-in "private/neighbors-oracle.rkt" exact-terms u)
         (only-in "private/neighbors-radius-oracle.rkt" graph-lists radius-rows radius-searched))

(define η (expt 2 -149))

(define (γ k)
  (/ (* k u) (- 1 (* k u))))

(define (exact-squared q x)
  (for/sum ([a (in-list q)] [b (in-list x)]) (expt (- (inexact->exact a) (inexact->exact b)) 2)))

(define (entries G)
  (match-define (list indptr indices data) (graph-lists G))
  (define cols (list->vector indices))
  (define vals (list->vector data))
  (for/list ([a (in-list indptr)]
             [b (in-list (cdr indptr))])
    (for/hash ([e (in-range a b)])
      (values (vector-ref cols e) (vector-ref vals e)))))

(define (in-band? e v d)
  (define g (γ (+ d 2)))
  (define c (* (inexact->exact (sqrt (* (+ d 1) (exact->inexact η)))) (+ 1 (expt 2 -40))))
  (define vv (inexact->exact v))
  (and (<= e (expt (/ (+ vv c) (- 1 g)) 2))
       (or (<= vv c) (>= e (expt (/ (- vv c) (+ 1 g)) 2)))))

(test-gpu "entries lie inside the radius up to float32 rounding, non-entries outside, distances close"
  (for ([d (in-list '(1 2 3))])
    (define-values (X Q)
      (seeded (+ 40 d) (lambda () (split-at (uniform-rows 360 d) 300))))
    (define radius 0.2)
    (define r² (expt (inexact->exact radius) 2))
    (define slack (* (+ d 2) η))
    (define rows (entries (radius-searched X Q radius 'distance)))
    (test-case (format "d ~a" d)
      (for* ([(q held) (in-parallel (in-list Q) (in-list rows))]
             [(x j) (in-parallel (in-list X) (in-naturals))])
        (define e (exact-squared q x))
        (define v (hash-ref held j #f))
        (if v
            (begin
              (check-true (<= e (+ (* r² (+ 1 (γ (+ d 4)))) slack)) (format "entry ~a" j))
              (check-true (in-band? e v d) (format "distance ~a" j)))
            (check-true (>= e (- (* r² (- 1 (γ (+ d 4)))) slack)) (format "non-entry ~a" j)))))))

(test-gpu "self mode never holds a row itself but holds its duplicates"
  (define X (seeded 7 (lambda () (kind-rows 'duplicates 400 2))))
  (define rows (radius-rows (radius-searched X #f 1e-3 'connectivity)))
  (for ([row (in-list rows)]
        [i (in-naturals)])
    (check-true (not (memv i row)) (format "row ~a holds itself" i))
    (for ([j (in-range (* 4 (quotient i 4)) (+ 4 (* 4 (quotient i 4))))]
          #:unless (= i j))
      (check-true (and (memv j row) #t) (format "row ~a lacks its twin ~a" i j))))
  (check-equal? (graph-lists (radius-searched '((0.5 0.5)) #f 1.0 'connectivity)) '((0 0) () ()))
  (check-equal? (shape (radius-searched '((0.5 0.5)) #f 1.0 'connectivity)) '(1 1))
  (define same (for/list ([_ (in-range 50)]) '(0.25 0.75)))
  (check-equal? (last (car (graph-lists (radius-searched same #f 1e-3 'distance)))) 2450))

(define (fitted-graph X Q radius kws)
  (define r
    (keyword-apply nearest-neighbors-fit
                   (map car kws)
                   (map cdr kws)
                   (list (list*->device-matrix X #:dtype 'float32))))
  (nearest-neighbors-radius-neighbors-graph r
                                            (and Q (list*->device-matrix Q #:dtype 'float32))
                                            #:radius radius
                                            #:mode 'distance))

(define fit-algorithms
  '(((#:algorithm . brute)) ((#:algorithm . rbc))
                            ((#:algorithm . auto))
                            ((#:algorithm . auto) (#:n-neighbors . 100))
                            ((#:algorithm . ivfflat))))

(define (filter-rbc kws)
  (if (equal? kws '((#:algorithm . rbc)))
      '((#:algorithm . brute))
      kws))

(test-gpu "every fit algorithm gives the same graph"
  (for ([d (in-list '(1 2 3))])
    (define-values (X Q) (seeded (+ 50 d) (lambda () (split-at (uniform-rows 1100 d) 1000))))
    (for ([q (in-list (list Q #f))])
      (define graphs
        (for/list ([kws (in-list fit-algorithms)])
          (graph-lists (fitted-graph X q 0.1 (if (= d 1) (filter-rbc kws) kws)))))
      (for ([g (in-list (cdr graphs))]
            [kws (in-list (cdr fit-algorithms))])
        (check-equal? g (car graphs) (format "d ~a ~a ~a" d kws (if q "query" "self")))))))

(test-gpu "a float64 X and query give the graph of their float32 rounding"
  (define-values (X Q)
    (seeded 9
            (lambda ()
              (split-at (for/list ([_ (in-range 600)])
                          (list (random) (random)))
                        500))))
  (for ([mode (in-list '(connectivity distance))])
    (check-equal? (graph-lists (radius-searched X Q 0.1 mode #:dtype 'float64))
                  (graph-lists (radius-searched (float32-rows X) (float32-rows Q) 0.1 mode)))))

(define (permuted xs π)
  (define v (make-vector (length xs) #f))
  (for ([x (in-list xs)]
        [p (in-list π)])
    (vector-set! v p x))
  (vector->list v))

(test-gpu "permuting the fitted rows maps the columns; permuting the queries permutes the rows"
  (define-values (X Q) (seeded 12 (lambda () (split-at (uniform-rows 900 2) 800))))
  (define π (seeded 13 (lambda () (shuffle (build-list 800 values)))))
  (define base (entries (radius-searched X Q 0.1 'distance)))
  (define moved (entries (radius-searched (permuted X π) Q 0.1 'distance)))
  (define πv (list->vector π))
  (check-equal? moved
                (for/list ([row (in-list base)])
                  (for/hash ([(j v) (in-hash row)])
                    (values (vector-ref πv j) v))))
  (define σ (seeded 14 (lambda () (shuffle (build-list 100 values)))))
  (check-equal? (entries (radius-searched X (permuted Q σ) 0.1 'distance)) (permuted base σ)))

(test-gpu "a larger radius holds every pair a smaller one holds; a tiny radius holds exact matches"
  (define-values (X Q) (seeded 15 (lambda () (split-at (uniform-rows 900 3) 800))))
  (define graphs
    (for/list ([radius (in-list '(0.05 0.1 0.2))])
      (radius-rows (radius-searched X Q radius 'connectivity))))
  (for ([small (in-list graphs)]
        [large (in-list (cdr graphs))])
    (for ([a (in-list small)]
          [b (in-list large)])
      (check-true (for/and ([j (in-list a)])
                    (and (memv j b) #t)))))
  (define queries (append (take X 10) (take Q 10)))
  (check-equal? (radius-rows (radius-searched X queries 1e-30 'connectivity))
                (append (for/list ([i (in-range 10)])
                          (list i))
                        (for/list ([_ (in-range 10)])
                          '()))))

(test-gpu "the graph's shape, dtypes and rows are canonical"
  (define-values (X Q) (seeded 16 (lambda () (split-at (uniform-rows 700 2) 600))))
  (for* ([q (in-list (list Q #f))]
         [mode (in-list '(connectivity distance))])
    (define G (radius-searched X q 0.1 mode))
    (match-define (list indptr _ data) (graph-lists G))
    (check-equal? (shape G) (list (if q 100 600) 600))
    (check-equal? (list (dtype G) (dtype (csr-indices G)) (dtype (csr-indptr G)))
                  '(float32 int32 int32))
    (check-true (apply <= indptr))
    (check-true (for/and ([row (in-list (radius-rows G))])
                  (or (null? row) (apply < row))))
    (if (eq? mode 'connectivity)
        (check-true (andmap (lambda (v) (= v 1.0)) data))
        (check-true (andmap (lambda (v) (>= v 0.0)) data)))))

(test-gpu "every k-nearest neighbour surely inside the radius is in the radius graph"
  (define-values (X Q) (seeded 17 (lambda () (split-at (grid-rows 440 2) 400))))
  (define radius 1.5)
  (define r (nearest-neighbors-fit (list*->device-matrix X #:dtype 'float32) #:algorithm 'brute))
  (define Qd (list*->device-matrix Q #:dtype 'float32))
  (define-values (D I) (nearest-neighbors-kneighbors r Qd #:n-neighbors 7))
  (define terms (exact-terms 'euclidean X Q))
  (define rows
    (radius-rows (nearest-neighbors-radius-neighbors-graph r Qd #:radius radius)))
  (define limit (- (* (expt (inexact->exact radius) 2) (- 1 (γ 6))) (* 4 η)))
  (for ([Ds (in-list (device-matrix->list* D))]
        [Is (in-list (device-matrix->list* I))]
        [row (in-list rows)]
        [i (in-naturals)])
    (define sure
      (for/list ([dist (in-list Ds)]
                 [j (in-list Is)]
                 #:when (let* ([t (vector-ref (vector-ref terms i) j)]
                               [D² (expt (inexact->exact dist) 2)]
                               [ε (+ (cdr t) (* 4 u (+ (car t) (cdr t))))])
                          (< (+ D² ε) limit)))
        j))
    (check-true (for/and ([j (in-list sure)])
                  (and (memv j row) #t)))
    (check-true (>= (length row) (length sure)))))
