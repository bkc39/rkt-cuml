#lang racket/base

(require (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-kneighbors-graph)
         (only-in racket/list make-list take)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-false check-true)
         (only-in raft
                  csr-indices
                  csr-indptr
                  device-matrix->list*
                  dtype
                  list*->device-matrix
                  nnz
                  shape)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/linear-data.rkt" law-case)
         (only-in "private/neighbors-data.rkt" all-metrics grid-rows seeded uniform-rows usable)
         (only-in "private/neighbors-graph-data.rkt" graph-parts graph-rows stepped-indptr)
         (only-in "private/neighbors-laws.rkt" rows-for)
         (only-in "private/neighbors-oracle.rkt" metric-p tie-equal?))

(define k 10)

(define (on rows)
  (list*->device-matrix rows #:dtype 'float32))

(define (fitted rows metric)
  (nearest-neighbors-fit (on rows) #:metric metric #:p (metric-p metric)))

(define (check-graph-law r Q mode exact?)
  (define-values (D I) (nearest-neighbors-kneighbors r Q #:n-neighbors k))
  (define-values (indptr indices data)
    (graph-parts (nearest-neighbors-kneighbors-graph r Q #:n-neighbors k #:mode mode)))
  (define Ds (device-matrix->list* D))
  (define Is (device-matrix->list* I))
  (check-equal? indptr (stepped-indptr (length Ds) k))
  (check-equal? data
                (if (eq? mode 'distance)
                    (apply append Ds)
                    (make-list (* k (length Ds)) 1.0)))
  (if exact?
      (check-equal? indices (apply append Is))
      (check-true (tie-equal? Ds Is Ds (graph-rows k indices)))))

(define (split rows n)
  (values (take rows n) (list-tail rows n)))

(test-gpu "G1: the graph is kneighbors' search, under every metric, with and without X"
  (for* ([metric (in-list all-metrics)]
         [query? '(#t #f)]
         [mode '(connectivity distance)])
    (law-case (format "graph ~a ~a ~a" metric (if query? "query" "self") mode)
      (define d (if (eq? metric 'haversine) 2 8))
      (define-values (X Q) (split (usable metric (rows-for metric 340 d 11)) 300))
      (check-graph-law (fitted X metric) (and query? (on (take Q 40))) mode #t))))

(define grid-metrics
  '(sqeuclidean euclidean manhattan chebyshev minkowski canberra cosine correlation inner-product))

(test-gpu "G1: on a grid, the graph's indices equal kneighbors' up to ties"
  (for* ([metric (in-list grid-metrics)]
         [query? '(#t #f)]
         [mode '(connectivity distance)])
    (law-case (format "graph grid ~a ~a ~a" metric (if query? "query" "self") mode)
      (define-values (X Q) (split (usable metric (seeded 12 (lambda () (grid-rows 260 4)))) 200))
      (check-graph-law (fitted X metric) (and query? (on (take Q 30))) mode #f))))

(test-gpu "G2: shape, nnz, dtypes, no self entry, and stored zeros"
  (define X (seeded 13 (lambda () (uniform-rows 50 4))))
  (define r (fitted X 'euclidean))
  (define G (nearest-neighbors-kneighbors-graph r (on (take X 7)) #:n-neighbors 3))
  (check-equal? (shape G) '(7 50))
  (check-equal? (nnz G) 21)
  (check-equal? (map dtype (list G (csr-indices G) (csr-indptr G))) '(float32 int32 int32))
  (define self (nearest-neighbors-kneighbors-graph r #:n-neighbors 4 #:mode 'distance))
  (check-equal? (shape self) '(50 50))
  (check-equal? (nnz self) 200)
  (define-values (_indptr indices _data) (graph-parts self))
  (for ([row (in-list (graph-rows 4 indices))]
        [i (in-naturals)])
    (check-false (memv i row) (format "row ~a keeps itself" i)))
  (match-define (list x₀ x₁ x₂ x₃ _ ...) X)
  (define doubled (fitted (cons x₃ X) 'manhattan))
  (define-values (indptr₀ indices₀ data₀)
    (graph-parts (nearest-neighbors-kneighbors-graph doubled #:n-neighbors 1 #:mode 'distance)))
  (check-equal? indptr₀ (stepped-indptr 51 1))
  (match-define (list i₀ _ _ _ i₄ _ ...) indices₀)
  (match-define (list d₀ _ _ _ d₄ _ ...) data₀)
  (check-equal? (list i₀ d₀ i₄ d₄) '(4 0.0 0 0.0))
  (define-values (_p _i data₁)
    (graph-parts (nearest-neighbors-kneighbors-graph doubled
                                                     (on (list x₀ x₁ x₂))
                                                     #:n-neighbors 2
                                                     #:mode 'distance)))
  (match-define (list e₀ _ e₁ _ e₂ _) data₁)
  (check-equal? (list e₀ e₁ e₂) '(0.0 0.0 0.0)))
