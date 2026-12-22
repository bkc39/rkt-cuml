#lang racket/base

(require (only-in cuml
                  native-model-released?
                  nearest-neighbors
                  nearest-neighbors-model
                  nearest-neighbors?)
         (only-in cuml/estimator
                  estimator-params
                  estimator-set-params
                  fit
                  fitted?
                  kneighbors
                  kneighbors-graph
                  neighbors?
                  radius-neighbors-graph)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-kneighbors-graph
                  nearest-neighbors-radius-neighbors-graph
                  nearest-neighbors-result-X
                  nearest-neighbors-result-fit-method
                  nearest-neighbors-result-index)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-false check-true test-case)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/neighbors-data.rkt" listed)
         (only-in "private/neighbors-graph-data.rkt" graph-parts graph-rows)
         (only-in "private/neighbors-oracle.rkt" tie-equal?))

(define rows
  (for/list ([i (in-range 30)])
    (list (* 0.5 (modulo (* 7 i) 13)) (* 0.25 (modulo (* 5 i) 11)) (* 0.125 (modulo (* 3 i) 17)))))

(define (check-same-search estimator procedure)
  (match-define (list D I) (call-with-values estimator listed))
  (match-define (list D* I*) (call-with-values procedure listed))
  (check-equal? D D*)
  (check-true (tie-equal? D I D* I*)))

(test-case "parameters round-trip and print"
  (define e (nearest-neighbors #:n-neighbors 3 #:metric 'minkowski #:p 3))
  (check-true (nearest-neighbors? e))
  (check-true (neighbors? e))
  (check-false (fitted? e))
  (check-equal? (hash-ref (estimator-params e) 'n-neighbors) 3)
  (check-equal? (hash-ref (estimator-params e) 'p) 3)
  (check-equal? (estimator-params (estimator-set-params e (estimator-params e))) (estimator-params e))
  (check-equal? (hash-ref (estimator-params (estimator-set-params e (hash 'metric 'cosine))) 'metric)
                'cosine)
  (check-equal? (format "~v" (nearest-neighbors #:n-neighbors 3))
                "#<nearest-neighbors #:n-neighbors 3>")
  (check-equal? (format "~v" (nearest-neighbors)) "#<nearest-neighbors>"))

(test-gpu "fit and kneighbors equal the procedures, with and without X"
  (for ([dt (in-list dtypes)])
    (test-case (format "~a" dt)
      (define X (list*->device-matrix rows #:dtype dt))
      (define Q (list*->device-matrix (list (car rows) '(1.0 1.0 1.0)) #:dtype dt))
      (define e (fit (nearest-neighbors #:n-neighbors 4 #:metric 'manhattan) X '(ignored)))
      (define r (nearest-neighbors-fit X #:n-neighbors 4 #:metric 'manhattan))
      (check-true (fitted? e))
      (check-equal? (device-matrix->list* (nearest-neighbors-result-X (nearest-neighbors-model e)))
                    (device-matrix->list* (nearest-neighbors-result-X r)))
      (check-same-search (lambda () (kneighbors e Q)) (lambda () (nearest-neighbors-kneighbors r Q)))
      (check-same-search (lambda () (kneighbors e)) (lambda () (nearest-neighbors-kneighbors r)))
      (check-same-search (lambda () (kneighbors e Q #:n-neighbors 2))
                         (lambda () (nearest-neighbors-kneighbors r Q #:n-neighbors 2)))
      (check-same-search (lambda () (kneighbors e #:n-neighbors 2))
                         (lambda () (nearest-neighbors-kneighbors r #:n-neighbors 2))))))

(define (check-same-graph estimator procedure D)
  (define-values (indptr indices data) (graph-parts (estimator)))
  (define-values (indptr* indices* data*) (graph-parts (procedure)))
  (match-define (cons row _) D)
  (define k (length row))
  (check-equal? (list indptr data) (list indptr* data*))
  (check-true (tie-equal? D (graph-rows k indices) D (graph-rows k indices*))))

(test-gpu "kneighbors-graph equals the procedure, with and without X, in both modes"
  (define X (list*->device-matrix rows #:dtype 'float32))
  (define Q (list*->device-matrix '((0.1 0.2 0.3) (1.0 1.0 1.0)) #:dtype 'float32))
  (define e (fit (nearest-neighbors #:n-neighbors 4 #:metric 'manhattan) X))
  (define r (nearest-neighbors-fit X #:n-neighbors 4 #:metric 'manhattan))
  (for* ([query (in-list (list Q #f))]
         [k (in-list '(#f 2))]
         [mode (in-list '(connectivity distance))])
    (define-values (D _I) (nearest-neighbors-kneighbors r query #:n-neighbors k))
    (test-case (format "~a ~a ~a" (and query 'Q) k mode)
      (check-same-graph (lambda () (kneighbors-graph e query #:n-neighbors k #:mode mode))
                        (lambda ()
                          (nearest-neighbors-kneighbors-graph r query #:n-neighbors k #:mode mode))
                        (device-matrix->list* D))))
  (define-values (D _I) (nearest-neighbors-kneighbors r Q))
  (check-same-graph (lambda () (kneighbors-graph e Q))
                    (lambda () (nearest-neighbors-kneighbors-graph r Q #:mode 'connectivity))
                    (device-matrix->list* D))
  (check-cuml-error 'logic
                    "kneighbors-graph: mode: expected 'connectivity or 'distance, got 'weights"
                    (lambda () (kneighbors-graph e Q #:mode 'weights))))

(test-gpu "radius-neighbors-graph equals the procedure, with and without X, in both modes"
  (define X (list*->device-matrix rows #:dtype 'float32))
  (define Q (list*->device-matrix '((0.1 0.2 0.3) (1.0 1.0 1.0)) #:dtype 'float64))
  (define e (fit (nearest-neighbors #:radius 1.5) X))
  (define r (nearest-neighbors-fit X #:radius 1.5))
  (for* ([query (in-list (list Q #f))]
         [radius (in-list '(#f 0.75))]
         [mode (in-list '(connectivity distance))])
    (test-case (format "~a ~a ~a" (and query 'Q) radius mode)
      (define-values (indptr indices data)
        (graph-parts (radius-neighbors-graph e query #:radius radius #:mode mode)))
      (check-equal? (list indptr indices data)
                    (call-with-values
                     (lambda ()
                       (graph-parts
                        (nearest-neighbors-radius-neighbors-graph r query #:radius radius #:mode mode)))
                     list))))
  (check-equal? (call-with-values (lambda () (graph-parts (radius-neighbors-graph e Q))) list)
                (call-with-values
                 (lambda () (graph-parts (nearest-neighbors-radius-neighbors-graph r Q #:radius 1.5)))
                 list))
  (check-cuml-error 'logic
                    "radius-neighbors-graph: radius: expected a positive finite real, got 0"
                    (lambda () (radius-neighbors-graph e Q #:radius 0))))

(test-gpu "the estimator refuses a sample weight, an unfitted search, and names the generic"
  (define X (list*->device-matrix rows #:dtype 'float32))
  (check-cuml-error 'logic
                    "fit: nearest-neighbors takes no sample-weight"
                    (lambda () (fit (nearest-neighbors) X #:sample-weight X)))
  (check-cuml-error 'logic
                    "kneighbors: nearest-neighbors is not fitted"
                    (lambda () (kneighbors (nearest-neighbors) X)))
  (check-cuml-error
   'logic
   "kneighbors: n-neighbors: expected at most 29 (the fitted rows less one, without X), got 30"
   (lambda () (kneighbors (fit (nearest-neighbors) X) #:n-neighbors 30)))
  (check-cuml-error 'logic
                    "fit: metric: 'l2 is spelled 'euclidean here"
                    (lambda () (fit (nearest-neighbors #:metric 'l2) X))))

(test-gpu "every algorithm searches through the estimator as through its model, and a refit leaves the first index live"
  (define X (list*->device-matrix rows #:dtype 'float32))
  (define Q (list*->device-matrix (list (car rows) '(1.0 1.0 1.0)) #:dtype 'float32))
  (for ([algorithm (in-list '(brute ivfflat ivfpq rbc))])
    (test-case (format "~a" algorithm)
      (define e (fit (nearest-neighbors #:algorithm algorithm #:nlist 4 #:n-neighbors 4) X))
      (define r (nearest-neighbors-model e))
      (check-equal? (nearest-neighbors-result-fit-method r) algorithm)
      (check-same-search (lambda () (kneighbors e Q)) (lambda () (nearest-neighbors-kneighbors r Q)))
      (check-same-search (lambda () (kneighbors e)) (lambda () (nearest-neighbors-kneighbors r)))
      (define-values (D _I) (nearest-neighbors-kneighbors r Q))
      (check-same-graph (lambda () (kneighbors-graph e Q #:mode 'distance))
                        (lambda () (nearest-neighbors-kneighbors-graph r Q #:mode 'distance))
                        (device-matrix->list* D))
      (define refit (nearest-neighbors-model (fit e X)))
      (check-true (or (eq? algorithm 'brute)
                      (not (native-model-released? (nearest-neighbors-result-index r)))))
      (check-equal? (nearest-neighbors-result-fit-method refit) algorithm))))
