#lang racket/base

(require (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-kneighbors-graph
                  nearest-neighbors-result-effective-metric
                  nearest-neighbors-result-effective-p)
         (only-in cuml/neighbors/private/native libcuml-version)
         (only-in json json-null)
         (only-in racket/function curry)
         (only-in racket/list take)
         (only-in racket/match match-define)
         (only-in racket/math nan?)
         racket/runtime-path
         (only-in racket/sequence in-slice sequence->list)
         (only-in racket/string string-replace)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft csr-indices csr-indptr device-matrix->list* dtype list*->device-matrix shape)
         (only-in "neighbors-data.rkt"
                  all-metrics
                  case-rows
                  ncase-d
                  ncase-n
                  ncase-name
                  ncase-seed
                  referee-cases)
         (only-in "neighbors-graph-data.rkt" graph-parts graph-rows)
         (only-in "neighbors-oracle.rkt" check-rows exact-terms tie-equal? u)
         (only-in "neighbors-radius-oracle.rkt" graph-lists radius-rows radius-searched)
         (only-in "python-env.rkt"
                  bits->floats
                  floats->bits
                  matrix->bits
                  python-sklearn-version
                  twin-default-params
                  twin-results))

(provide (struct-out radius-twin)
         (struct-out twin)
         answers
         check-cuml-radius-twins
         check-sklearn-radius-twins
         radius-request
         check-cuml-graph-twins
         check-cuml-twins
         graph-search
         graph-twins
         check-sklearn-twins
         neighbors-twin-params
         request
         sklearn-metrics
         twin-configs)

(define-runtime-path script "../python/neighbors_twin.py")

(struct twin (name X Q metric p k dtype) #:transparent)

(struct graph-twin twin (mode) #:transparent)

(define (python-name metric)
  (string-replace (symbol->string metric) "-" "_"))

(define (p->json p)
  (if (eqv? p +inf.0) "inf" p))

(define (twin-configs)
  (append (for/list ([metric (in-list all-metrics)]
                     #:unless (eq? metric 'minkowski))
            (cons metric 2))
          (for/list ([p (in-list '(3 1 2 +inf.0))])
            (cons 'minkowski p))))

(define (request op t)
  (match-define (twin _ X Q metric p k dt) t)
  (hasheq 'op op
          'dtype (symbol->string dt)
          'd (length (car X))
          'X (matrix->bits dt X)
          'Q (if Q
                 (matrix->bits dt Q)
                 (json-null))
          'metric (python-name metric)
          'p (p->json p)
          'k k))

(define (graph-request t)
  (hash-set (request "cuml-graph" t) 'mode (symbol->string (graph-twin-mode t))))

(define (answers requests)
  (twin-results script
                requests
                #:expected-cuml libcuml-version
                #:expected-sklearn python-sklearn-version))

(define (fitted t #:algorithm [algorithm 'brute])
  (match-define (twin _ X Q metric p _ dt) t)
  (values (nearest-neighbors-fit (list*->device-matrix X #:dtype dt)
                                 #:algorithm algorithm
                                 #:metric metric
                                 #:p p)
          (and Q (list*->device-matrix Q #:dtype dt))))

(define (searched-lists r Q k)
  (define-values (D I) (nearest-neighbors-kneighbors r Q #:n-neighbors k))
  (values (device-matrix->list* D) (device-matrix->list* I)))

(define (ours t)
  (define-values (r Q) (fitted t))
  (searched-lists r Q (twin-k t)))

(define (our-graph t mode)
  (define-values (r Q) (fitted t))
  (nearest-neighbors-kneighbors-graph r Q #:n-neighbors (twin-k t) #:mode mode))

(define (graph-search t)
  (define-values (_indptr indices data) (graph-parts (our-graph t 'distance)))
  (values (graph-rows (twin-k t) data) (graph-rows (twin-k t) indices)))

(define (clamped metric rows)
  (if (eq? metric 'jensenshannon)
      (for/list ([row (in-list rows)])
        (for/list ([v (in-list row)])
          (if (nan? v) 0.0 v)))
      rows))

(define (check-cuml-twins twins #:op [op "cuml-kneighbors"] #:algorithm [algorithm 'brute])
  (for ([t (in-list twins)]
        [theirs (in-list (answers (map (curry request op) twins)))])
    (test-case (twin-name t)
      (define k (twin-k t))
      (define-values (r Q) (fitted t #:algorithm algorithm))
      (define-values (D I) (searched-lists r Q k))
      (define D*
        (clamped (twin-metric t)
                 (sequence->list
                  (in-slice k (bits->floats 'float32 (hash-ref theirs 'distances_bits))))))
      (define I* (hash-ref theirs 'indices))
      (check-equal? (map (lambda (row) (floats->bits 'float32 row)) D)
                    (map (lambda (row) (floats->bits 'float32 row)) D*))
      (check-true (tie-equal? D I D* I*))
      (check-equal? (python-name (nearest-neighbors-result-effective-metric r))
                    (hash-ref theirs 'effective_metric))
      (check-equal? (nearest-neighbors-result-effective-p r)
                    (let ([p (hash-ref theirs 'effective_p)]) (and (not (eq? p (json-null))) p))))))

(define sklearn-metrics
  '(sqeuclidean euclidean manhattan chebyshev minkowski canberra cosine correlation haversine))

(define (selection metric v)
  (define e (inexact->exact v))
  (if (eq? metric 'euclidean)
      (* e e)
      e))

(define (check-sklearn-twins twins #:op [op "sklearn-kneighbors"] #:search [search ours])
  (define full
    (for/list ([t (in-list twins)])
      (struct-copy twin t [k (- (length (twin-X t)) (if (twin-Q t) 0 1))])))
  (for ([t (in-list twins)]
        [theirs (in-list (answers (map (curry request op) full)))])
    (test-case (format "~a ~a" op (twin-name t))
      (match-define (twin _ X Q metric p k _dt) t)
      (define self (not Q))
      (define ε-terms (exact-terms metric X (or Q X) #:p p))
      (define terms
        (for/vector ([Ds (in-list (hash-ref theirs 'distances))]
                     [Is (in-list (hash-ref theirs 'indices))]
                     [ε-row (in-vector ε-terms)]
                     [i (in-naturals)])
          (define row (make-vector (length X) (cons 0 0)))
          (for ([d (in-list Ds)]
                [j (in-list Is)])
            (vector-set! row j (cons (selection metric d) (cdr (vector-ref ε-row j)))))
          (when self
            (vector-set! row i (cons 0 (cdr (vector-ref ε-row i)))))
          row))
      (define-values (D I) (search t))
      (check-rows metric terms D I k #:self self #:name "TS"))))

(define self-dropping-metrics '(cosine correlation inner-product))

(define (graph-twins query? [mode 'distance])
  (for*/list ([c (in-list (referee-cases))]
              #:when (and (= (ncase-seed c) 1) (= (ncase-d c) 3))
              [config (in-list (twin-configs))]
              #:unless (and (not query?) (memq (car config) self-dropping-metrics)))
    (match-define (cons metric p) config)
    (define-values (X Q) (case-rows c metric))
    (graph-twin (format "~a p ~a ~a ~a" metric p (ncase-name c) (if query? "query" "self"))
                (if query?
                    X
                    (take X 120))
                (and query? Q)
                metric
                p
                7
                'float32
                mode)))

(define (check-cuml-graph-twins twins)
  (for ([t (in-list twins)]
        [theirs (in-list (answers (map graph-request twins)))])
    (define mode (graph-twin-mode t))
    (test-case (format "graph ~a ~a" mode (twin-name t))
      (define G (our-graph t mode))
      (define-values (indptr indices data) (graph-parts G))
      (define k (twin-k t))
      (match-define (list data*)
        (clamped (twin-metric t) (list (bits->floats 'float32 (hash-ref theirs 'data_bits)))))
      (define-values (D _I) (ours t))
      (check-equal? (shape G) (hash-ref theirs 'shape))
      (check-equal? (map symbol->string
                         (list (dtype G) (dtype (csr-indices G)) (dtype (csr-indptr G))))
                    (hash-ref theirs 'dtypes))
      (check-equal? indptr (hash-ref theirs 'indptr))
      (check-equal? (floats->bits 'float32 data) (floats->bits 'float32 data*))
      (check-true
       (tie-equal? D (graph-rows k indices) D (graph-rows k (hash-ref theirs 'indices)))))))

(struct radius-twin (name X Q radius algorithm) #:transparent)

(define (radius-request op t)
  (match-define (radius-twin _ X Q radius algorithm) t)
  (hasheq 'op op
          'dtype "float32"
          'd (length (car X))
          'X (matrix->bits 'float32 X)
          'Q (if Q
                 (matrix->bits 'float32 Q)
                 (json-null))
          'radius radius
          'algorithm (symbol->string algorithm)))

(define (subset? small large)
  (for/and ([j (in-list small)])
    (and (memv j large) #t)))

(define (radius-graph-of t)
  (match-define (radius-twin _ X Q radius algorithm) t)
  (radius-searched X Q radius 'connectivity #:algorithm algorithm))

(define (check-cuml-radius-twins twins)
  (for ([t (in-list twins)]
        [theirs (in-list (answers (map (curry radius-request "cuml-radius-graph") twins)))])
    (test-case (format "radius ~a" (radius-twin-name t))
      (define G (radius-graph-of t))
      (define mine (radius-rows G))
      (define their-rows (hash-ref theirs 'rows))
      (check-equal? (shape G) (hash-ref theirs 'shape))
      (check-equal? (hash-ref theirs 'dtypes) '("float64" "int32" "int32"))
      (check-equal? (map dtype (list G (csr-indices G) (csr-indptr G))) '(float32 int32 int32))
      (check-true (andmap subset? their-rows mine))
      (check-equal? mine their-rows))))

(define η (expt 2 -149))

(define (γ k)
  (/ (* k u) (- 1 (* k u))))

(define (exact-squared q x)
  (for/sum ([a (in-list q)] [b (in-list x)]) (expt (- (inexact->exact a) (inexact->exact b)) 2)))

(define (check-sklearn-radius-twins twins)
  (for ([t (in-list twins)]
        [theirs (in-list (answers (map (curry radius-request "sklearn-radius-graph") twins)))])
    (match-define (radius-twin name X Q radius _) t)
    (test-case (format "sklearn radius ~a" name)
      (define d (length (car X)))
      (define r² (expt (inexact->exact radius) 2))
      (define slack (* (+ d 2) η))
      (define (in-band? q j)
        (define e (exact-squared q (list-ref X j)))
        (<= (- (* r² (- 1 (γ (+ d 4)))) slack) e (+ (* r² (+ 1 (γ (+ d 4)))) slack)))
      (match-define (list indptr indices data) (graph-lists (radius-searched X Q radius 'distance)))
      (define cols (list->vector indices))
      (define vals (list->vector data))
      (for ([q (in-list (or Q X))]
            [a (in-list indptr)]
            [b (in-list (cdr indptr))]
            [Ds (in-list (hash-ref theirs 'distances))]
            [Is (in-list (hash-ref theirs 'indices))])
        (define mine
          (for/hash ([e (in-range a b)])
            (values (vector-ref cols e) (vector-ref vals e))))
        (define their (for/hash ([j (in-list Is)] [v (in-list Ds)]) (values j v)))
        (for ([j (in-list (append (hash-keys mine) Is))]
              #:unless (and (hash-ref mine j #f) (hash-ref their j #f)))
          (check-true (in-band? q j) (format "column ~a outside the band" j)))
        (for ([(j v) (in-hash mine)]
              #:when (hash-ref their j #f))
          (define w (inexact->exact (hash-ref their j)))
          (check-true (<= (abs (- (inexact->exact v) w)) (* (+ (γ (+ d 2)) (expt 2 -45)) w))
                      (format "column ~a: ~a against ~a" j v w)))))))

(define (neighbors-twin-params #:unbound unbound)
  (twin-default-params script
                       #:unbound unbound
                       #:expected-cuml libcuml-version
                       #:expected-sklearn python-sklearn-version))
