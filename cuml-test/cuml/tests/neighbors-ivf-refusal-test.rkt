#lang racket/base

(require (only-in cuml exn:fail:cuml? native-model-release!)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-result
                  nearest-neighbors-result-index
                  nearest-neighbors-result?)
         (only-in racket/dict in-dict)
         (only-in racket/list take)
         (only-in racket/match match match-define)
         (only-in rackunit check-pred check-true test-case)
         (only-in raft device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" check-cuml-error prefixed raised)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/neighbors-calls.rkt"
                  call-search
                  keyword-call
                  on
                  refused
                  search-prefix
                  searches)
         (only-in "private/neighbors-data.rkt" seeded uniform-rows))

(define rows (seeded 31 (lambda () (uniform-rows 40 3))))

(define (X-of name dt)
  (case name
    [(rows) (on rows dt)]
    [(empty) (device-matrix 0 3 #:dtype dt)]
    [(wide) (on (seeded 32 (lambda () (uniform-rows 40 4))) dt)]
    [(two) (on (take rows 2) dt)]
    [(one-column) (on (seeded 33 (lambda () (uniform-rows 40 1))) dt)]
    [(sixteen) (on (seeded 34 (lambda () (uniform-rows 40 16))) dt)]))

(define (message-of spec)
  (match spec
    [(? string?) spec]
    [`(count ,key ,v) (format "~a: expected an exact integer from 1 to 2147483647, got ~e" key v)]
    [`(n-bits ,v) (format "n-bits: expected an exact integer from 4 to 8, got ~e" v)]
    [`(ivf ,metric ,method)
     (format
      "metric: '~a is not supported by '~a; expected 'euclidean, 'sqeuclidean, 'cosine or 'inner-product"
      metric
      method)]
    [`(rbc ,metric)
     (format "metric: '~a is not supported by 'rbc; expected 'euclidean or 'haversine" metric)]
    [`(whole-codes ,M ,bits)
     (format
      "M: expected M times n-bits to be a multiple of 8, got ~a times ~a; change #:M or #:n-bits"
      M
      bits)]))

(define fit-rows
  '(((count nlist 0) rows ((#:nlist . 0)))
    ((count nlist 1.5) rows ((#:nlist . 1.5)))
    ((count nlist 2147483648) rows ((#:nlist . 2147483648)))
    ((count nprobe 0) rows ((#:nprobe . 0)))
    ((count nprobe two) rows ((#:nprobe . two)))
    ((count M 0) rows ((#:M . 0)))
    ((count M -1) rows ((#:M . -1) (#:algorithm . ivfpq)))
    ((n-bits 3) rows ((#:n-bits . 3)))
    ((n-bits 9) rows ((#:n-bits . 9) (#:algorithm . ivfpq)))
    ((n-bits 8.0) rows ((#:n-bits . 8.0)))
    ((n-bits #f) rows ((#:n-bits . #f)))
    ("algorithm: expected 'auto, 'brute, 'ivfflat, 'ivfpq or 'rbc, got 'ivf"
     rows
     ((#:algorithm . ivf) (#:nlist . 0)))
    ("p: expected a real from 1 to 3.4028234663852886e+38, or +inf.0, got 0" rows
                                                                             ((#:p . 0) (#:nlist .
                                                                                                 0)))
    ((count nlist 0) rows ((#:nlist . 0) (#:nprobe . 0) (#:n-bits . 3)))
    ((count nprobe 0) rows ((#:nprobe . 0) (#:M . 0) (#:n-bits . 3)))
    ((ivf correlation ivfflat) rows ((#:algorithm . ivfflat) (#:metric . correlation)))
    ((ivf correlation ivfpq) rows ((#:algorithm . ivfpq) (#:metric . correlation)))
    ((ivf manhattan ivfpq) rows ((#:algorithm . ivfpq) (#:metric . manhattan)))
    ((ivf minkowski ivfflat) rows ((#:algorithm . ivfflat) (#:metric . minkowski) (#:p . 3)))
    ((ivf haversine ivfflat) rows ((#:algorithm . ivfflat) (#:metric . haversine)))
    ((rbc sqeuclidean) rows ((#:algorithm . rbc) (#:metric . sqeuclidean)))
    ((rbc manhattan) rows ((#:algorithm . rbc) (#:metric . minkowski) (#:p . 1)))
    ((rbc cosine) rows ((#:algorithm . rbc) (#:metric . cosine)))
    ("nlist: expected at most 40 (the rows of X), got 41" rows
                                                          ((#:algorithm . ivfflat) (#:nlist . 41)))
    ("nlist: expected at most 40 (the rows of X), got 41" rows ((#:algorithm . ivfpq) (#:nlist . 41)))
    ("M: expected at most 3 (the columns of X), got 4" rows ((#:algorithm . ivfpq) (#:M . 4)))
    ("metric 'haversine: X: expected 2 columns (latitude and longitude in radians), got 3"
     rows
     ((#:algorithm . rbc) (#:metric . haversine)))
    ((whole-codes "2 (cuVS's choice for d = 3)" 5) rows ((#:algorithm . ivfpq) (#:n-bits . 5)))
    ((whole-codes 3 5) rows ((#:algorithm . ivfpq) (#:M . 3) (#:n-bits . 5)))
    ((whole-codes "1 (cuVS's choice for d = 1)" 6) one-column
                                                   ((#:algorithm . ivfpq) (#:n-bits . 6)))))

(define order-rows
  '(((rbc cosine) empty ((#:algorithm . rbc) (#:metric . cosine)))
    ("algorithm 'rbc: X: expected at most 3 columns, got 4" wide ((#:algorithm . rbc)))
    ("metric 'haversine: X: expected 2 columns (latitude and longitude in radians), got 4"
     wide
     ((#:algorithm . rbc) (#:metric . haversine)))
    ("nlist: expected at most 2 (the rows of X), got 8" two ((#:algorithm . ivfpq) (#:M . 3)))
    ("nlist: expected at most 2 (the rows of X), got 8" two ((#:algorithm . ivfpq) (#:n-bits . 5)))
    ("M: expected at most 3 (the columns of X), got 4" rows
                                                       ((#:algorithm . ivfpq) (#:M . 4)
                                                                              (#:n-bits . 5)))))

(define (refuse-fits table)
  (for* ([dt (in-list dtypes)]
         [row (in-list table)])
    (match-define (list spec X kws) row)
    (define message (message-of spec))
    (test-case (format "~a ~a" dt message)
      (refused (string-append "nearest-neighbors-fit: " message)
               (lambda () (keyword-call nearest-neighbors-fit kws (X-of X dt)))))))

(test-gpu "the index keys and the algorithm's metrics are refused in order, in both dtypes"
  (refuse-fits fit-rows))

(test-gpu "the algorithm's metrics are refused before X's shape, and 'rbc's columns after it"
  (refuse-fits order-rows))

(test-gpu "index keys an algorithm does not use are checked and then ignored"
  (for ([row (in-list '((rows ((#:nlist . 41) (#:M . 9) (#:nprobe . 1000)))
                        (rows ((#:algorithm . ivfflat) (#:M . 9) (#:nlist . 40)))
                        (rows ((#:algorithm . rbc) (#:nlist . 41) (#:M . 9)))
                        (rows ((#:algorithm . ivfflat) (#:metric . minkowski) (#:p . 2)))
                        (rows ((#:algorithm . rbc) (#:metric . minkowski) (#:p . 2)))
                        (rows ((#:n-bits . 5)))
                        (rows ((#:algorithm . ivfflat) (#:n-bits . 5)))
                        (rows ((#:algorithm . ivfpq) (#:n-bits . 4)))
                        (rows ((#:algorithm . ivfpq) (#:M . 2) (#:n-bits . 4)))
                        (sixteen ((#:algorithm . ivfpq) (#:n-bits . 5)))
                        (one-column ((#:algorithm . ivfpq) (#:n-bits . 8)))))])
    (match-define (list X kws) row)
    (check-pred nearest-neighbors-result?
                (keyword-call nearest-neighbors-fit kws (X-of X 'float32))
                (format "~a ~a" X kws))))

(define (forgeries)
  (define X (on rows 'float32))
  (define ivfflat (nearest-neighbors-fit X #:algorithm 'ivfflat))
  (define brute (nearest-neighbors-fit X #:algorithm 'brute))
  (define rbc (nearest-neighbors-fit X #:algorithm 'rbc))
  (define (index-from fitted-rows kws)
    (nearest-neighbors-result-index (keyword-call nearest-neighbors-fit kws fitted-rows)))
  (define fewer (index-from (on (take rows 39) 'float32) '((#:algorithm . ivfflat))))
  (define narrower (index-from (on (map cdr rows) 'float32) '((#:algorithm . ivfflat))))
  (define squared (index-from X '((#:algorithm . ivfflat) (#:metric . sqeuclidean))))
  (define same-shape
    (index-from (on (seeded 35 (lambda () (uniform-rows 40 3))) 'float32) '((#:algorithm . ivfflat))))
  (define rbc-same-shape
    (index-from (on (seeded 35 (lambda () (uniform-rows 40 3))) 'float32) '((#:algorithm . rbc))))
  (define identical (nearest-neighbors-fit X #:algorithm 'ivfflat))
  (define released (nearest-neighbors-fit X #:algorithm 'ivfflat))
  (native-model-release! (nearest-neighbors-result-index released))
  (define ivf-index (nearest-neighbors-result-index ivfflat))
  `(("model: expected a native model, got #f"
     ,(struct-copy nearest-neighbors-result ivfflat [index #f]))
    (,(format "result: index: expected #f under 'brute, got ~e" ivf-index)
     ,(struct-copy nearest-neighbors-result brute [index ivf-index]))
    ("model: expected a ivfflat model, got a rbc model"
     ,(struct-copy nearest-neighbors-result ivfflat [index (nearest-neighbors-result-index rbc)]))
    ("model: expected a rbc model, got a ivfflat model"
     ,(struct-copy nearest-neighbors-result rbc [index ivf-index]))
    ("result: expected the index's 39 rows of 3 columns, got 40 by 3"
     ,(struct-copy nearest-neighbors-result ivfflat [index fewer]))
    ("result: expected the index's 40 rows of 2 columns, got 40 by 3"
     ,(struct-copy nearest-neighbors-result ivfflat [index narrower]))
    ("result: expected the index's metric code 0, got 1"
     ,(struct-copy nearest-neighbors-result ivfflat [index squared]))
    ("result: expected the index's metric code 1, got 2"
     ,(struct-copy nearest-neighbors-result ivfflat [effective-metric 'cosine]))
    ("result: expected the rows the index was built on, got other rows of 40 by 3"
     ,(struct-copy nearest-neighbors-result ivfflat [index same-shape]))
    ("result: expected the rows the index was built on, got other rows of 40 by 3"
     ,(struct-copy nearest-neighbors-result rbc [index rbc-same-shape]))
    ("result: expected the rows the index was built on, got other rows of 40 by 3"
     ,(struct-copy nearest-neighbors-result
                   ivfflat
                   [index (nearest-neighbors-result-index identical)]))
    ("model: expected a live model, got a released one" ,released)))

(test-gpu "a result's index is checked against the result before any search"
  (define Q (on (take rows 5) 'float32))
  (for* ([row (in-list (forgeries))]
         [(label query) (in-dict `((query ,Q) (self)))]
         [search-with (in-list searches)])
    (match-define (list message forged) row)
    (test-case (format "~a~a (~a)" (search-prefix search-with) message label)
      (refused (string-append (search-prefix search-with) message)
               (lambda () (apply call-search search-with forged query))))))

(define (padded? r row width)
  (exn:fail:cuml?
   (raised (lambda ()
             (nearest-neighbors-kneighbors r (on (list row) 'float32) #:n-neighbors width)))))

(define (first-padded r width)
  (for/first ([row (in-list rows)]
              [i (in-naturals)]
              #:when (padded? r row width))
    i))

(define (padded-message search-with name row width)
  (prefixed (format "~a~a: row ~a: the probed lists hold " (search-prefix search-with) name row)
            (regexp (format "^[0-9]+ rows, fewer than ~a; raise #:nprobe or lower #:nlist$" width))))

(test-gpu "an IVF row the probed lists cannot fill is refused, naming the row, under every metric"
  (define X (on rows 'float32))
  (for* ([algorithm (in-list '(ivfflat ivfpq))]
         [metric (in-list '(euclidean sqeuclidean cosine inner-product))])
    (define r
      (nearest-neighbors-fit X
                             #:algorithm algorithm
                             #:metric metric
                             #:nlist 40
                             #:nprobe 1
                             #:n-neighbors 10))
    (define query-row (first-padded r 10))
    (define self-row (first-padded r 11))
    (check-true (and query-row self-row #t) (format "~a ~a: some row is padded" algorithm metric))
    (for ([search-with (in-list searches)])
      (check-cuml-error 'logic
                        (padded-message search-with "X" query-row 10)
                        (lambda () (search-with r X)))
      (check-cuml-error 'logic
                        (padded-message search-with "result" self-row 11)
                        (lambda () (search-with r))))))
