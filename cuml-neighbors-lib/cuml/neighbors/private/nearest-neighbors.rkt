#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/deposit deposit-for/who)
         (only-in cuml/core/private/hyperparameters bound-params define-codes define-hyperparameters)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in cuml/core/private/model deposit->native-model/who live-anchor/who)
         (only-in cuml/core/private/scalars bounded-count/who flonum-of)
         (only-in racket/match match* match-define match-define-values struct*)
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

(define/who (algorithm-value who algorithm)
  (if (memq algorithm '(auto brute ivfflat ivfpq rbc))
      algorithm
      (logic-error "~a: algorithm: expected 'auto, 'brute, 'ivfflat, 'ivfpq or 'rbc, got ~e"
                   who
                   algorithm)))

(define (optional-count who key n)
  (and n (bounded-count/who who key n)))

(define (n-bits-value who n-bits)
  (if (and (exact-integer? n-bits) (<= 4 n-bits 8))
      n-bits
      (logic-error "~a: n-bits: expected an integer from 4 to 8, got ~e" who n-bits)))

(define ivf-metrics '(euclidean sqeuclidean cosine inner-product))

(define rbc-metrics '(euclidean haversine))

(define (supported who method metric)
  (define-values (accepted expected)
    (case method
      [(ivfflat ivfpq) (values ivf-metrics "'euclidean, 'sqeuclidean, 'cosine or 'inner-product")]
      [(rbc) (values rbc-metrics "'euclidean or 'haversine")]
      [else (values #f "")]))
  (when (and accepted (not (memq metric accepted)))
    (logic-error "~a: metric: '~a is not supported by '~a; expected ~a" who metric method expected)))

(define (index-fits who method rows columns nlist M)
  (when (and (eq? method 'rbc) (> columns 3))
    (logic-error "~a: algorithm 'rbc: X: expected at most 3 columns, got ~a" who columns))
  (when (and (memq method '(ivfflat ivfpq)) (> nlist rows))
    (logic-error "~a: nlist: expected at most ~a (the rows of X), got ~a" who rows nlist))
  (when (and (eq? method 'ivfpq) M (> M columns))
    (logic-error "~a: M: expected at most ~a (the columns of X), got ~a" who columns M)))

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
  (define algorithm (algorithm-value/who who (hash-ref params 'algorithm)))
  (define named (metric-value/who who (hash-ref params 'metric)))
  (define p₀ (p-value/who who (hash-ref params 'p)))
  (define nlist (bounded-count/who who 'nlist (hash-ref params 'nlist)))
  (define nprobe (optional-count who 'nprobe (hash-ref params 'nprobe)))
  (define M (optional-count who 'M (hash-ref params 'M)))
  (define n-bits (n-bits-value who (hash-ref params 'n-bits)))
  (define-values (searched searched-p) (effective named p₀))
  (supported who algorithm searched)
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
  (index-fits who algorithm rows columns nlist M)
  (define method (resolved algorithm rows columns searched k))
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
                            nlist
                            (or nprobe
                                (if (eq? method 'ivfpq) 3 2))
                            (or M 0)
                            n-bits))
  (match-define (list copy) (deposit->list out))
  (nearest-neighbors-result copy
                            rows
                            columns
                            k
                            searched
                            searched-p
                            method
                            (index-of who method model-out opaque-bytes)))

(define (index-of who method model-out opaque-bytes)
  (cond
    [(eq? method 'brute) #f]
    [else
     (match-define-values (model _)
       (deposit->native-model/who who
                                  method
                                  model-out
                                  cuml-neighbors-model-release-job
                                  #:opaque-bytes opaque-bytes))
     model]))

(define (index-anchor who method index)
  (cond
    [(not (eq? method 'brute)) (live-anchor/who who index method)]
    [index (logic-error "~a: result: index: expected #f under 'brute, got ~e" who index)]
    [else #f]))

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
