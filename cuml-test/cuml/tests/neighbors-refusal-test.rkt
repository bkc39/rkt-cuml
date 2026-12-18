#lang racket/base

(require (only-in cuml exn:fail:cuml?)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-kneighbors-graph
                  nearest-neighbors-result)
         (only-in racket/list partition)
         (only-in racket/match match match-define)
         (only-in rackunit check-equal? check-pred check-regexp-match test-case)
         (only-in raft device-matrix list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" scaled-rows)
         (only-in "private/cuml-error.rkt" check-cuml-error prefixed)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/neighbors-data.rkt" listed))

(define rows
  (for/list ([i (in-range 12)])
    (for/list ([j (in-range 3)])
      (+ 0.25 (* 0.5 (modulo (+ (* 7 i) (* 3 j)) 11))))))

(define (on xs dt)
  (list*->device-matrix xs #:dtype dt))

(define (with-row i row)
  (for/list ([r (in-list rows)]
             [j (in-naturals)])
    (if (= i j) row r)))

(define (with-cell v)
  (with-row 0 (cons v (cdr (car rows)))))

(define (columns k)
  (for/list ([row (in-list rows)])
    (for/list ([j (in-range k)])
      (list-ref row (modulo j 3)))))

(define (refused message thunk)
  (check-cuml-error 'logic message thunk))

(define searches
  `((,nearest-neighbors-kneighbors . "nearest-neighbors-kneighbors")
    (,nearest-neighbors-kneighbors-graph . "nearest-neighbors-kneighbors-graph")))

(define metric-list
  "'euclidean, 'sqeuclidean, 'manhattan, 'chebyshev, 'minkowski, 'canberra, 'cosine, 'correlation, 'inner-product, 'haversine or 'jensenshannon")

(define (p-refused p)
  (format "p: expected a real from 1 to 3.4028234663852886e+38, or +inf.0, got ~e" p))

(define fit-rows
  `(("n-neighbors: expected an exact integer from 1 to 2147483647, got 0" (#:n-neighbors . 0))
    ("n-neighbors: expected an exact integer from 1 to 2147483647, got 2.0" (#:n-neighbors . 2.0))
    ("algorithm: 'ivfflat is not supported yet; use 'auto or 'brute" (#:algorithm . ivfflat))
    ("algorithm: 'ivfpq is not supported yet; use 'auto or 'brute" (#:algorithm . ivfpq))
    ("algorithm: 'rbc is not supported yet; use 'auto or 'brute" (#:algorithm . rbc))
    ("algorithm: expected 'auto or 'brute, got 'kd-tree" (#:algorithm . kd-tree))
    ("metric: 'l2 is spelled 'euclidean here" (#:metric . l2))
    ("metric: 'l1 is spelled 'manhattan here" (#:metric . l1))
    ("metric: 'cityblock is spelled 'manhattan here" (#:metric . cityblock))
    ("metric: 'taxicab is spelled 'manhattan here" (#:metric . taxicab))
    ("metric: 'lp is spelled 'minkowski here" (#:metric . lp))
    ("metric: 'linf is spelled 'chebyshev here" (#:metric . linf))
    ("metric: 'inner_product is spelled 'inner-product here" (#:metric . inner_product))
    (,(format "metric: expected one of ~a, got 'braycurtis" metric-list) (#:metric . braycurtis))
    (,(p-refused 0) (#:p . 0))
    (,(p-refused -2) (#:p . -2))
    (,(p-refused +nan.0) (#:p . +nan.0))
    (,(p-refused 0.5) (#:p . 0.5))
    (,(p-refused 0.5) (#:p . 0.5) (#:metric . cosine))
    (,(p-refused 1e39) (#:p . 1e39))
    (,(p-refused 3.4028235e38) (#:p . 3.4028235e38))
    (,(p-refused 3.4028235e38) (#:p . 3.4028235e38) (#:metric . minkowski))
    (,(p-refused (expt 10 309)) (#:p . ,(expt 10 309)))
    (,(p-refused (expt 10 309)) (#:p . ,(expt 10 309)) (#:metric . chebyshev))
    ("n-neighbors: expected an exact integer from 1 to 2147483647, got 0" (#:n-neighbors . 0)
                                                                          (#:metric . l2))))

(define (fit-with dt kws [X-rows rows])
  (define sorted (sort kws keyword<? #:key car))
  (lambda ()
    (keyword-apply nearest-neighbors-fit (map car sorted) (map cdr sorted) (list (on X-rows dt)))))

(test-gpu "the hyperparameters are refused in table order, in both dtypes"
  (for* ([dt (in-list dtypes)]
         [row (in-list fit-rows)])
    (test-case (format "~a ~a" dt (car row))
      (refused (string-append "nearest-neighbors-fit: " (car row)) (fit-with dt (cdr row))))))

(test-gpu "X's shape is refused before the shim"
  (refused "nearest-neighbors-fit: X: expected a device-matrix of float32 or float64, got 'X"
           (lambda () (nearest-neighbors-fit 'X)))
  (refused (prefixed "nearest-neighbors-fit: X: expected a device-matrix of float32 or float64, got"
                     #rx"")
           (lambda () (nearest-neighbors-fit (device-matrix 2 2 #:dtype 'int32))))
  (for ([dt (in-list dtypes)])
    (refused "nearest-neighbors-fit: X: expected at least 1 row, got 0"
             (lambda () (nearest-neighbors-fit (device-matrix 0 3 #:dtype dt))))
    (refused "nearest-neighbors-fit: X: expected at least 1 column, got 0"
             (lambda () (nearest-neighbors-fit (device-matrix 3 0 #:dtype dt))))
    (for ([k (in-list '(1 3 4))])
      (refused (format (string-append "nearest-neighbors-fit: metric 'haversine: X: expected 2 "
                                      "columns (latitude and longitude in radians), got ~a")
                       k)
               (fit-with dt '((#:metric . haversine)) (columns k))))
    (refused "nearest-neighbors-fit: metric 'correlation: X: expected at least 2 columns, got 1"
             (fit-with dt '((#:metric . correlation)) (columns 1)))))

(define (scan-rows dt)
  `((#rx"^X: row 0, column 0: expected a finite value, got nan$" () ,(with-cell +nan.0))
    (#rx"^X: row 0, column 0: expected a finite value, got inf$" () ,(with-cell +inf.0))
    (#rx"^X: row 0, column 0: expected a finite value, got -inf$" () ,(with-cell -inf.0))
    (#rx"^X: row 0: expected a squared norm of at most 4.253529586511731e\\+37, got "
     ()
     ,(scaled-rows rows 1e19))
    ,@(if (eq? dt 'float64)
          `((#rx"^X: row 0: expected a squared norm of at most 4.253529586511731e\\+37, got "
             ()
             ,(with-cell 1e300)))
          '())
    (#rx"^X: row 3: expected a squared norm of at least [^ ]+ under cosine, got 0$"
     ((#:metric . cosine))
     ,(with-row 3 '(0.0 0.0 0.0)))
    (#rx"^X: row 0: expected a squared norm of at least [^ ]+ under cosine, got "
     ((#:metric . cosine))
     ,(scaled-rows rows 1e-25))
    (#rx"^X: row 2: expected a row that is not constant under correlation \\(centred squared norm at least [^ ]+ times its squared norm\\), got 0$"
     ((#:metric . correlation))
     ,(with-row 2 '(1.5 1.5 1.5)))
    (#rx"^X: row 0, column 1: expected a nonnegative value under jensenshannon, got -0.25$"
     ((#:metric . jensenshannon))
     ,(with-row 0 '(0.5 -0.25 0.75)))
    (#rx"^X: the sum of \\|x − y\\|\\^p can overflow float32 \\(bound [^ ]+\\); rescale X or lower #:p$"
     ((#:metric . minkowski) (#:p . 30))
     ,(scaled-rows rows 10))))

(test-gpu "the shim's scans refuse what cuVS would search silently, at fit and at kneighbors"
  (for* ([dt (in-list dtypes)]
         [row (in-list (scan-rows dt))])
    (define-values (pattern kws bad) (apply values row))
    (test-case (format "~a ~a" dt pattern)
      (refused (prefixed "nearest-neighbors-fit: " pattern) (fit-with dt kws bad))
      (define good ((fit-with dt kws)))
      (for ([search (in-list searches)])
        (match-define (cons search-with name) search)
        (refused (prefixed (string-append name ": ") pattern)
                 (lambda () (search-with good (on bad dt))))))))

(test-gpu "minkowski at p 60 on X·10, the pinned upstream row, is refused at fit"
  (for ([dt (in-list dtypes)])
    (refused (prefixed "nearest-neighbors-fit: "
                       #rx"^X: the sum of \\|x − y\\|\\^p can overflow float32 \\(bound ")
             (fit-with dt '((#:metric . minkowski) (#:p . 60)) (scaled-rows rows 10)))))

(define (search-rows dt)
  `(("result: expected a nearest-neighbors-result, got 'r" r)
    ("X: expected #f or a device-matrix of float32 or float64, got 'X" #f X)
    ("X: expected 3 columns, got 2" #f ,(on '((1.0 2.0)) dt))
    ("X: expected 3 columns, got 2" #f ,(device-matrix 0 2 #:dtype dt))
    ("X: expected at least 1 row, got 0" #f ,(device-matrix 0 3 #:dtype dt))
    ("n-neighbors: expected an exact integer from 1 to 2147483647, got 0" #f
                                                                          ,(on rows dt)
                                                                          (#:n-neighbors . 0))
    ("n-neighbors: expected an exact integer from 1 to 2147483647, got 0" #f (#:n-neighbors . 0))
    ("n-neighbors: expected at most 12 (the fitted rows), got 13" #f
                                                                  ,(on rows dt)
                                                                  (#:n-neighbors . 13))
    ("n-neighbors: expected at most 11 (the fitted rows less one, without X), got 12"
     #f
     (#:n-neighbors . 12))
    ("n-neighbors: expected at most 11 (the fitted rows less one, without X), got 12" twelve)))

(define (search-call search-with positional named)
  (define sorted (sort named keyword<? #:key car))
  (lambda () (keyword-apply search-with (map car sorted) (map cdr sorted) positional)))

(define (fitted-for which dt)
  (case which
    [(r) 'r]
    [(twelve) (nearest-neighbors-fit (on rows dt) #:n-neighbors 12)]
    [else (nearest-neighbors-fit (on rows dt))]))

(test-gpu "kneighbors and the graph refuse their result, X and k in order"
  (for* ([dt (in-list dtypes)]
         [search (in-list searches)]
         [row (in-list (search-rows dt))])
    (match-define (cons search-with name) search)
    (match-define (list* message which arguments) row)
    (define-values (named positional) (partition pair? arguments))
    (test-case (format "~a ~a ~a" dt name message)
      (refused (string-append name ": " message)
               (search-call search-with (cons (fitted-for which dt) positional) named)))))

(define (mode-rows dt)
  `(("X: expected #f or a device-matrix of float32 or float64, got 'X" X)
    ("mode: expected 'connectivity or 'distance, got 'weights")
    ("mode: expected 'connectivity or 'distance, got 'weights" ,(on '((1.0 2.0)) dt))
    ("mode: expected 'connectivity or 'distance, got \"distance\"" #f (#:mode . "distance"))))

(test-gpu "the graph refuses its mode after X's type"
  (define r (nearest-neighbors-fit (on rows 'float32)))
  (for ([row (in-list (mode-rows 'float32))])
    (match-define (cons message arguments) row)
    (define-values (named positional) (partition pair? arguments))
    (refused (string-append "nearest-neighbors-kneighbors-graph: " message)
             (search-call nearest-neighbors-kneighbors-graph
                          (cons r positional)
                          (if (null? named)
                              '((#:mode . weights))
                              named)))))

(test-gpu "a one-row fit has no self-mode neighbours"
  (define r (nearest-neighbors-fit (on '((1.0 2.0 3.0)) 'float32)))
  (refused (string-append "nearest-neighbors-kneighbors: n-neighbors: expected at most 0 (the "
                          "fitted rows less one, without X), got 5")
           (lambda () (nearest-neighbors-kneighbors r))))

(test-gpu "a forged result whose metric code is unknown is refused by the shim"
  (define r (nearest-neighbors-fit (on rows 'float32)))
  (define forged (struct-copy nearest-neighbors-result r [effective-metric 'braycurtis]))
  (refused (prefixed "nearest-neighbors-kneighbors: " #rx"metric")
           (lambda () (nearest-neighbors-kneighbors forged (on rows 'float32)))))

(define (queries query)
  (list (list (on query 'float32)) '()))

(define (searching forged query [search-with nearest-neighbors-kneighbors])
  (lambda () (apply search-with forged query)))

(test-gpu "a forged result is re-validated before the search"
  (define r (nearest-neighbors-fit (on rows 'float32)))
  (for* ([p (in-list '(0.0 +nan.0 3.4028235e38))]
         [query (in-list (queries rows))]
         [search (in-list searches)])
    (match-define (cons search-with name) search)
    (refused (string-append name ": " (p-refused p))
             (searching
              (struct-copy nearest-neighbors-result r [effective-metric 'minkowski] [effective-p p])
              query
              search-with)))
  (refused (string-append "nearest-neighbors-kneighbors: metric 'haversine: result: expected 2 "
                          "columns (latitude and longitude in radians), got 3")
           (lambda ()
             (nearest-neighbors-kneighbors
              (struct-copy nearest-neighbors-result r [effective-metric 'haversine])
              (on rows 'float32))))
  (define zero-row (nearest-neighbors-fit (on (with-row 3 '(0.0 0.0 0.0)) 'float32)))
  (refused
   (prefixed "nearest-neighbors-kneighbors: "
             #rx"^result: row 3: expected a squared norm of at least [^ ]+ under cosine, got 0$")
   (lambda ()
     (nearest-neighbors-kneighbors
      (struct-copy nearest-neighbors-result zero-row [effective-metric 'cosine])))))

(define non-finite #rx"^result: row 0, column 0: expected a finite value, got nan$")

(define forged-rows
  `((,non-finite euclidean ,(with-cell +nan.0))
    (#rx"^result: row 0: expected a squared norm of at most 4.253529586511731e\\+37, got "
     euclidean
     ,(with-cell 1e19))
    (,non-finite jensenshannon ,(with-cell +nan.0))))

(test-gpu "a forged result's rows are scanned as fit scans X, before the query"
  (define r (nearest-neighbors-fit (on rows 'float32)))
  (for* ([row (in-list forged-rows)]
         [query (in-list (queries (with-cell -inf.0)))]
         [search (in-list searches)])
    (match-define (list pattern metric bad) row)
    (match-define (cons search-with name) search)
    (refused (prefixed (string-append name ": ") pattern)
             (searching
              (struct-copy nearest-neighbors-result r [X (on bad 'float32)] [effective-metric metric])
              query
              search-with))))

(test-gpu "a forged exact p is searched as its flonum twin"
  (define r (nearest-neighbors-fit (on rows 'float32)))
  (for* ([twins (in-list '((minkowski 3 3.0) (euclidean 2 #f)))]
         [query (in-list (queries rows))])
    (match-define (list metric exact twin) twins)
    (define (searched p)
      (call-with-values
       (searching (struct-copy nearest-neighbors-result r [effective-metric metric] [effective-p p])
                  query)
       listed))
    (check-equal? (searched exact) (searched twin))))

(define (by-2^ k)
  (exact->inexact (expt 2 k)))

(define large-row (list (+ (by-2^ 62) (by-2^ 38) (by-2^ 32)) (- (by-2^ 62) (by-2^ 38) (by-2^ 33))))

(define small-row
  (list (- (by-2^ -63) (by-2^ -88) (by-2^ -93)) (+ (by-2^ -63) (by-2^ -88) (by-2^ -93))))

(define narrowed-edges
  `((,(string-append "row 0: expected a squared norm of at most 4.253529586511731e+37, "
                     "got 4.253529840041889e+37")
     ((#:metric . euclidean))
     (,large-row (0.0 0.0) (1.0 1.0)))
    (,(string-append "row 0: expected a squared norm of at least 2.350988701644575e-38 "
                     "under cosine, got 2.3509885615147286e-38")
     ((#:metric . cosine))
     (,small-row (1.0 2.0) (2.0 1.0)))
    (,(string-append "row 0: expected a row that is not constant under correlation (centred "
                     "squared norm at least 1.1920932507792863e-06 times its squared norm), "
                     "got 1.192085895521638e-06")
     ((#:metric . correlation))
     ((1.0 1.0 1.0023179126) (1.0 2.0 3.0) (3.0 1.0 2.0)))
    (,(string-append "the sum of |x − y|^p can overflow float32 (bound 8.50706738449679e+37); "
                     "rescale X or lower #:p")
     ((#:metric . minkowski) (#:p . 30))
     ((8.85914771400786 0.0 0.0) (0.0 0.0 0.0) (1.0 0.0 0.0)))))

(define (or-refused thunk)
  (with-handlers ([exn:fail:cuml? exn-message])
    (thunk)))

(define (searched-or-refused thunk)
  (or-refused (lambda () (call-with-values thunk listed))))

(test-gpu "a float64 X at a threshold is refused by fit once narrowed"
  (for ([edge (in-list narrowed-edges)])
    (match-define (list message kws X) edge)
    (test-case (format "~a" kws)
      (refused (string-append "nearest-neighbors-fit: X: " message) (fit-with 'float64 kws X)))))

(test-gpu "a float64 query is bounded once narrowed: refused, or finite distances"
  (define r
    (nearest-neighbors-fit (on '((-0.5000000596046448)) 'float32)
                           #:metric 'minkowski
                           #:p 488415936
                           #:n-neighbors 1))
  (match (searched-or-refused
          (lambda () (nearest-neighbors-kneighbors r (on '((0.5000000894079671)) 'float64))))
    [(? string? message)
     (check-regexp-match
      #rx"^nearest-neighbors-kneighbors: X: the sum of \\|x − y\\|\\^p can overflow"
      message)]
    [(list D _)
     (for* ([row (in-list D)]
            [d (in-list row)])
       (check-pred rational? d (format "~a" D)))]))
