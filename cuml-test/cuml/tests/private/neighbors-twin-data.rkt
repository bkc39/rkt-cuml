#lang racket/base

(require (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-result-effective-metric
                  nearest-neighbors-result-effective-p)
         (only-in cuml/neighbors/private/native libcuml-version)
         (only-in json json-null)
         (only-in racket/list take)
         (only-in racket/match match-define)
         (only-in racket/math nan?)
         racket/runtime-path
         (only-in racket/string string-replace)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in "neighbors-data.rkt" all-metrics case-rows ncase-n ncase-name)
         (only-in "neighbors-oracle.rkt" check-rows exact-terms tie-equal?)
         (only-in "python-env.rkt"
                  bits->floats
                  floats->bits
                  matrix->bits
                  python-sklearn-version
                  twin-default-params
                  twin-results))

(provide (struct-out twin)
         check-cuml-twins
         check-sklearn-twins
         neighbors-twin-params
         sklearn-metrics
         twin-configs)

(define-runtime-path script "../python/neighbors_twin.py")

(struct twin (name X Q metric p k dtype) #:transparent)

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

(define (answers op twins)
  (twin-results script
                (for/list ([t (in-list twins)])
                  (request op t))
                #:expected-cuml libcuml-version
                #:expected-sklearn python-sklearn-version))

(define (ours t)
  (match-define (twin _ X Q metric p k dt) t)
  (define r (nearest-neighbors-fit (list*->device-matrix X #:dtype dt) #:metric metric #:p p))
  (define-values (D I)
    (nearest-neighbors-kneighbors r (and Q (list*->device-matrix Q #:dtype dt)) #:n-neighbors k))
  (values r (device-matrix->list* D) (device-matrix->list* I)))

(define (rows-of flat k)
  (if (null? flat)
      '()
      (cons (take flat k) (rows-of (list-tail flat k) k))))

(define (clamped metric rows)
  (if (eq? metric 'jensenshannon)
      (for/list ([row (in-list rows)])
        (for/list ([v (in-list row)])
          (if (nan? v) 0.0 v)))
      rows))

(define (check-cuml-twins twins)
  (for ([t (in-list twins)]
        [theirs (in-list (answers "cuml-kneighbors" twins))])
    (test-case (twin-name t)
      (define-values (r D I) (ours t))
      (define k (twin-k t))
      (define D*
        (clamped (twin-metric t)
                 (rows-of (bits->floats 'float32 (hash-ref theirs 'distances_bits)) k)))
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

(define (check-sklearn-twins twins)
  (define full
    (for/list ([t (in-list twins)])
      (struct-copy twin t [k (- (length (twin-X t)) (if (twin-Q t) 0 1))])))
  (for ([t (in-list twins)]
        [theirs (in-list (answers "sklearn-kneighbors" full))])
    (test-case (format "sklearn ~a" (twin-name t))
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
      (define-values (_r D I) (ours t))
      (check-rows metric terms D I k #:self self #:name "TS"))))

(define (neighbors-twin-params #:unbound unbound)
  (twin-default-params script
                       #:unbound unbound
                       #:expected-cuml libcuml-version
                       #:expected-sklearn python-sklearn-version))
