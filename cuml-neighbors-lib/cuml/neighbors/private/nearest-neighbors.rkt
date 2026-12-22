#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/deposit deposit-for/who)
         (only-in cuml/core/private/hyperparameters bound-params define-codes define-hyperparameters)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in cuml/core/private/model deposit->native-model/who live-anchor/who)
         (only-in cuml/core/private/scalars bounded-count/who flonum-of)
         (only-in racket/match match match* match-define struct*)
         (only-in racket/string string-join)
         (only-in raft current-device-resources device-matrix? dtype shape)
         (only-in raft/unsafe deposit->device-csr-matrix deposit->list)
         (only-in "native.rkt"
                  cuml-neighbors-fit-job
                  cuml-neighbors-kneighbors-job
                  cuml-neighbors-model-release-job))

(provide algorithm-code
         metric-code
         (struct-out nearest-neighbors-result)
         nearest-neighbors-fit
         nearest-neighbors-fit/who
         nearest-neighbors-kneighbors
         nearest-neighbors-kneighbors-graph
         nearest-neighbors-kneighbors-graph/who
         nearest-neighbors-kneighbors/who
         nearest-neighbors-params)

(define-hyperparameters nearest-neighbors-params
  [n-neighbors 5]
  [algorithm 'auto]
  [metric 'euclidean]
  [p 2]
  [nlist 8]
  [nprobe #f]
  [M #f]
  [n-bits 8])

(define-codes algorithm-code [brute 0] [ivfflat 1] [ivfpq 2] [rbc 3])

(define-codes metric-code
              [sqeuclidean 0]
              [euclidean 1]
              [cosine 2]
              [manhattan 3]
              [inner-product 6]
              [chebyshev 7]
              [canberra 8]
              [minkowski 9]
              [correlation 10]
              [haversine 13]
              [jensenshannon 15])

(define-codes graph-layout [matrices 0] [connectivity 1] [distance 2])

(struct nearest-neighbors-result
        (X n-samples-fit n-features-in n-neighbors effective-metric effective-p fit-method index))

(define aliases
  '((l2 . euclidean) (l1 . manhattan)
                     (cityblock . manhattan)
                     (taxicab . manhattan)
                     (lp . minkowski)
                     (linf . chebyshev)
                     (inner_product . inner-product)))

;; cuVS 26.8.1's index<IdxT>::calculate_pq_dim, the pq_dim it builds with for M 0.
(define wide-pq-columns 128)
(define pq-dim-step 32)
(define bits-per-byte 8)

(define (cuvs-pq-dim columns)
  (define halved
    (if (>= columns wide-pq-columns)
        (quotient columns 2)
        columns))
  (define rounded (* pq-dim-step (quotient halved pq-dim-step)))
  (if (positive? rounded)
      rounded
      (arithmetic-shift 1 (sub1 (integer-length halved)))))

(struct index-request (rows columns metric nlist M bits))

(define (check-rbc-columns who request)
  (match-define (struct* index-request ([columns columns])) request)
  (when (> columns 3)
    (logic-error "~a: algorithm 'rbc: X: expected at most 3 columns, got ~a" who columns)))

(define (check-cosine-columns who request)
  (match-define (struct* index-request ([columns columns] [metric metric])) request)
  (when (and (eq? metric 'cosine) (< columns 2))
    (logic-error "~a: metric 'cosine: algorithm 'ivfflat: X: expected at least 2 columns, got ~a"
                 who
                 columns)))

(define (check-nlist who request)
  (match-define (struct* index-request ([rows rows] [nlist nlist])) request)
  (when (> nlist rows)
    (logic-error "~a: nlist: expected at most ~a (the rows of X), got ~a" who rows nlist)))

(define (check-M who request)
  (match-define (struct* index-request ([columns columns] [M M])) request)
  (when (and M (> M columns))
    (logic-error "~a: M: expected at most ~a (the columns of X), got ~a" who columns M)))

(define (check-whole-codes who request)
  (match-define (struct* index-request ([columns columns] [M M] [bits bits])) request)
  (define pq-dim (or M (cuvs-pq-dim columns)))
  (unless (zero? (modulo (* pq-dim bits) bits-per-byte))
    (logic-error
     (string-append "~a: M: expected M times n-bits to be a multiple of 8, got ~a times ~a; "
                    "change #:M or #:n-bits")
     who
     (or M (format "~a (cuVS's choice for d = ~a)" pq-dim columns))
     bits)))

(define index-checks
  (hasheq 'rbc-columns
          check-rbc-columns
          'cosine-columns
          check-cosine-columns
          'nlist
          check-nlist
          'M
          check-M
          'whole-codes
          check-whole-codes))

(struct index-method (metrics nprobe checks))

(define (method metrics nprobe . tags)
  (index-method metrics nprobe (map (lambda (tag) (hash-ref index-checks tag)) tags)))

(define ivf-metrics '(euclidean sqeuclidean cosine inner-product))

(define index-methods
  (hasheq 'brute
          (method #f #f)
          'auto
          (method #f #f)
          'ivfflat
          (method ivf-metrics 2 'cosine-columns 'nlist)
          'ivfpq
          (method ivf-metrics 3 'nlist 'M 'whole-codes)
          'rbc
          (method '(euclidean haversine) #f 'rbc-columns)))

(define (method-of algorithm)
  (hash-ref index-methods algorithm))

(define/who (algorithm-value who algorithm)
  (if (or (eq? algorithm 'auto) (<= 0 (algorithm-code algorithm)))
      algorithm
      (logic-error "~a: algorithm: expected 'auto, 'brute, 'ivfflat, 'ivfpq or 'rbc, got ~e"
                   who
                   algorithm)))

(define (optional-count who key n)
  (and n (bounded-count/who who key n)))

(define (quoted-choices symbols)
  (string-join (map (lambda (s) (format "'~a" s)) symbols) ", " #:before-last " or "))

(define (refuse-unsupported who algorithm metric)
  (define metrics (index-method-metrics (method-of algorithm)))
  (unless (or (not metrics) (memq metric metrics))
    (logic-error "~a: metric: '~a is not supported by '~a; expected ~a"
                 who
                 metric
                 algorithm
                 (quoted-choices metrics))))

(define (index-fits who algorithm request)
  (for ([check (in-list (index-method-checks (method-of algorithm)))])
    (check who request)))

(define rbc-metrics (index-method-metrics (method-of 'rbc)))

(define (resolved method rows columns metric k)
  (cond
    [(not (eq? method 'auto)) method]
    [(and (<= 2 columns 3) (memq metric rbc-metrics) (<= (* k k) rows)) 'rbc]
    [else 'brute]))

(define/who (metric-value who metric)
  (cond
    [(and (symbol? metric) (<= 0 (metric-code metric))) metric]
    [(assq metric aliases)
     =>
     (lambda (alias) (logic-error "~a: metric: '~a is spelled '~a here" who metric (cdr alias)))]
    [else
     (logic-error
      (string-append "~a: metric: expected one of 'euclidean, 'sqeuclidean, 'manhattan, 'chebyshev, "
                     "'minkowski, 'canberra, 'cosine, 'correlation, 'inner-product, 'haversine or "
                     "'jensenshannon, got ~e")
      who
      metric)]))

(define most-float 3.4028234663852886e+38)

(define/who (p-value who p)
  (cond
    [(eqv? p +inf.0) p]
    [(and (rational? p) (<= 1 p most-float)) (flonum-of p)]
    [else (logic-error "~a: p: expected a real from 1 to ~a, or +inf.0, got ~e" who most-float p)]))

(define (effective metric p)
  (match* (metric p)
    [('minkowski 1.0) (values 'manhattan #f)]
    [('minkowski 2.0) (values 'euclidean #f)]
    [('minkowski +inf.0) (values 'chebyshev #f)]
    [('minkowski _) (values 'minkowski p)]
    [(_ _) (values metric #f)]))

(define (float-matrix? X)
  (and (device-matrix? X) (memq (dtype X) '(float32 float64)) #t))

(define (some-rows who X)
  (match-define (list rows columns) (shape X))
  (when (zero? rows)
    (logic-error "~a: X: expected at least 1 row, got 0" who))
  (values rows columns))

(define/who (nearest-neighbors-fit who
                                   X
                                   #:hyperparameters nearest-neighbors-params
                                   #:resources [resources (current-device-resources)])
  (unless (float-matrix? X)
    (logic-error "~a: X: expected a device-matrix of float32 or float64, got ~e" who X))
  (define params (bound-params nearest-neighbors-params))
  (define k (bounded-count/who who 'n-neighbors (hash-ref params 'n-neighbors)))
  (define requested (algorithm-value/who who (hash-ref params 'algorithm)))
  (define named (metric-value/who who (hash-ref params 'metric)))
  (define p₀ (p-value/who who (hash-ref params 'p)))
  (define lists (bounded-count/who who 'nlist (hash-ref params 'nlist)))
  (define probes (optional-count who 'nprobe (hash-ref params 'nprobe)))
  (define pq-dim (optional-count who 'M (hash-ref params 'M)))
  (define bits (bounded-count/who who 'n-bits (hash-ref params 'n-bits) #:least 4 #:most 8))
  (define-values (searched searched-p) (effective named p₀))
  (refuse-unsupported who requested searched)
  (define-values (rows columns) (some-rows who X))
  (when (zero? columns)
    (logic-error "~a: X: expected at least 1 column, got 0" who))
  (when (and (eq? named 'haversine) (not (= columns 2)))
    (logic-error
     "~a: metric 'haversine: X: expected 2 columns (latitude and longitude in radians), got ~a"
     who
     columns))
  (when (and (eq? named 'correlation) (= columns 1))
    (logic-error "~a: metric 'correlation: X: expected at least 2 columns, got 1" who))
  (index-fits who requested (index-request rows columns searched lists pq-dim bits))
  (define method (resolved requested rows columns searched k))
  (define out (deposit-for/who who resources))
  (define model-out (deposit-for/who who resources))
  (define opaque-bytes
    (cuml-neighbors-fit-job who
                            resources
                            X
                            out
                            model-out
                            (metric-code searched)
                            (or searched-p 0.0)
                            (algorithm-code method)
                            lists
                            (or probes (index-method-nprobe (method-of method)) 0)
                            (or pq-dim 0)
                            bits))
  (match-define (list copy) (deposit->list out))
  (nearest-neighbors-result copy
                            rows
                            columns
                            k
                            searched
                            searched-p
                            method
                            (fitted-index who method model-out opaque-bytes copy)))

(define index-rows (make-ephemeron-hasheq))

(define (native-index who method model-out opaque-bytes)
  (define-values (model _)
    (deposit->native-model/who who
                               method
                               model-out
                               cuml-neighbors-model-release-job
                               #:opaque-bytes opaque-bytes))
  model)

(define (keeping index rows)
  (hash-set! index-rows index rows)
  index)

(define (fitted-index who method model-out opaque-bytes copy)
  (and (not (eq? method 'brute)) (keeping (native-index who method model-out opaque-bytes) copy)))

(define (index-anchor who method index)
  (define brute? (eq? method 'brute))
  (cond
    [(and brute? index) (logic-error "~a: result: index: expected #f under 'brute, got ~e" who index)]
    [brute? #f]
    [else (live-anchor/who who index method)]))

(define (neighbour-count who k rows query?)
  (define most
    (if query?
        rows
        (sub1 rows)))
  (cond
    [(<= k most) k]
    [query? (logic-error "~a: n-neighbors: expected at most ~a (the fitted rows), got ~a" who most k)]
    [else
     (logic-error "~a: n-neighbors: expected at most ~a (the fitted rows less one, without X), got ~a"
                  who
                  most
                  k)]))

(define (searched who result X n-neighbors mode resources)
  (match-define (struct* nearest-neighbors-result
                         ([X fitted] [n-samples-fit rows]
                                     [n-features-in columns]
                                     [n-neighbors default-k]
                                     [effective-metric metric]
                                     [effective-p p]
                                     [fit-method method]
                                     [index index]))
    result)
  (unless (and (device-matrix? fitted) (eq? (dtype fitted) 'float32))
    (logic-error "~a: result: X: expected a float32 device-matrix, got ~e" who fitted))
  (define fitted-shape (shape fitted))
  (unless (equal? fitted-shape (list rows columns))
    (logic-error "~a: result: X: expected shape ~a (n-samples-fit by n-features-in), got ~a"
                 who
                 (list rows columns)
                 fitted-shape))
  (define searched-p
    (if (eq? metric 'minkowski)
        (p-value/who who p)
        0.0))
  (define m
    (cond
      [(not X) rows]
      [else
       (match-define (list _ given) (shape X))
       (unless (= given columns)
         (logic-error "~a: X: expected ~a columns, got ~a" who columns given))
       (define-values (queries _) (some-rows who X))
       queries]))
  (define k
    (neighbour-count who (bounded-count/who who 'n-neighbors (or n-neighbors default-k)) rows X))
  (define anchor (index-anchor who method index))
  (define out (deposit-for/who who resources))
  (cuml-neighbors-kneighbors-job who
                                 resources
                                 fitted
                                 anchor
                                 X
                                 out
                                 k
                                 (metric-code metric)
                                 searched-p
                                 (graph-layout mode)
                                 (algorithm-code method))
  (values out (list m rows)))

(define (search-arguments who result X)
  (unless (nearest-neighbors-result? result)
    (logic-error "~a: result: expected a nearest-neighbors-result, got ~e" who result))
  (unless (or (not X) (float-matrix? X))
    (logic-error "~a: X: expected #f or a device-matrix of float32 or float64, got ~e" who X)))

(define/who (nearest-neighbors-kneighbors who
                                          result
                                          [X #f]
                                          #:n-neighbors [n-neighbors #f]
                                          #:resources [resources (current-device-resources)])
  (search-arguments who result X)
  (define-values (out _) (searched who result X n-neighbors 'matrices resources))
  (apply values (deposit->list out)))

(define/who (nearest-neighbors-kneighbors-graph who
                                                result
                                                [X #f]
                                                #:n-neighbors [n-neighbors #f]
                                                #:mode [mode 'connectivity]
                                                #:resources [resources (current-device-resources)])
  (search-arguments who result X)
  (unless (memq mode '(connectivity distance))
    (logic-error "~a: mode: expected 'connectivity or 'distance, got ~e" who mode))
  (define-values (out extents) (searched who result X n-neighbors mode resources))
  (deposit->device-csr-matrix out #:shape extents))
