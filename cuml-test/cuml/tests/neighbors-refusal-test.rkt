#lang racket/base

(require (only-in cuml exn:fail:cuml?)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-kneighbors-graph
                  nearest-neighbors-result)
         (only-in racket/list append* take)
         (only-in racket/match match match-define)
         (only-in rackunit check-equal? check-pred check-regexp-match test-case)
         (only-in raft device-matrix device-matrix->list* list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" scaled-rows)
         (only-in "private/cuml-error.rkt" check-cuml-error prefixed)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/neighbors-data.rkt" listed)
         (only-in "private/neighbors-graph-data.rkt" graph-parts))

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

(define searches (list nearest-neighbors-kneighbors nearest-neighbors-kneighbors-graph))

(define (named search-with)
  (string-append (symbol->string (object-name search-with)) ": "))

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
      (for ([search-with (in-list searches)])
        (refused (prefixed (named search-with) pattern)
                 (lambda () (search-with good (on bad dt))))))))

(test-gpu "minkowski at p 60 on X·10, the pinned upstream row, is refused at fit"
  (for ([dt (in-list dtypes)])
    (refused (prefixed "nearest-neighbors-fit: "
                       #rx"^X: the sum of \\|x − y\\|\\^p can overflow float32 \\(bound ")
             (fit-with dt '((#:metric . minkowski) (#:p . 60)) (scaled-rows rows 10)))))

(define (search-rows dt)
  (define r (nearest-neighbors-fit (on rows dt)))
  (define r12 (nearest-neighbors-fit (on rows dt) #:n-neighbors 12))
  (define one-row (nearest-neighbors-fit (on '((1.0 2.0 3.0)) dt)))
  (define X (on rows dt))
  `(("result: expected a nearest-neighbors-result, got 'r" ,(lambda (search) (search 'r)))
    ("X: expected #f or a device-matrix of float32 or float64, got 'X" ,(lambda (search)
                                                                          (search r 'X)))
    ("X: expected 3 columns, got 2" ,(lambda (search) (search r (on '((1.0 2.0)) dt))))
    ("X: expected 3 columns, got 2" ,(lambda (search) (search r (device-matrix 0 2 #:dtype dt))))
    ("X: expected at least 1 row, got 0" ,(lambda (search) (search r (device-matrix 0 3 #:dtype dt))))
    ("n-neighbors: expected an exact integer from 1 to 2147483647, got 0"
     ,(lambda (search) (search r X #:n-neighbors 0)))
    ("n-neighbors: expected an exact integer from 1 to 2147483647, got 0"
     ,(lambda (search) (search r #:n-neighbors 0)))
    ("n-neighbors: expected at most 12 (the fitted rows), got 13" ,(lambda (search)
                                                                     (search r X #:n-neighbors 13)))
    ("n-neighbors: expected at most 11 (the fitted rows less one, without X), got 12"
     ,(lambda (search) (search r #:n-neighbors 12)))
    ("n-neighbors: expected at most 11 (the fitted rows less one, without X), got 12"
     ,(lambda (search) (search r12)))
    ("n-neighbors: expected at most 0 (the fitted rows less one, without X), got 5"
     ,(lambda (search) (search one-row)))))

(test-gpu "kneighbors and the graph refuse their result, X and k in order"
  (for* ([dt (in-list dtypes)]
         [row (in-list (search-rows dt))]
         [search-with (in-list searches)])
    (match-define (list message call) row)
    (test-case (format "~a ~a~a" dt (named search-with) message)
      (refused (string-append (named search-with) message) (lambda () (call search-with))))))

(define (mode-rows r dt)
  (define graph nearest-neighbors-kneighbors-graph)
  `(("X: expected #f or a device-matrix of float32 or float64, got 'X"
     ,(lambda () (graph r 'X #:mode 'weights)))
    ("mode: expected 'connectivity or 'distance, got 'weights" ,(lambda () (graph r #:mode 'weights)))
    ("mode: expected 'connectivity or 'distance, got 'weights"
     ,(lambda () (graph r (on '((1.0 2.0)) dt) #:mode 'weights)))
    ("mode: expected 'connectivity or 'distance, got \"distance\"" ,(lambda ()
                                                                      (graph r #:mode "distance")))))

(test-gpu "the graph refuses its mode after X's type"
  (define r (nearest-neighbors-fit (on rows 'float32)))
  (for ([row (in-list (mode-rows r 'float32))])
    (match-define (list message call) row)
    (refused (string-append "nearest-neighbors-kneighbors-graph: " message) call)))

(define (queries query)
  (list (list (on query 'float32)) '()))

(define (searching search-with forged query)
  (lambda () (apply search-with forged query)))

(define (shape-forgeries r)
  (define X20 (on (append rows (take rows 8)) 'float32))
  (define X64 (on rows 'float64))
  (define X-int32 (device-matrix 12 3 #:dtype 'int32))
  `(("result: X: expected shape (11 3) (n-samples-fit by n-features-in), got (12 3)"
     ,(struct-copy nearest-neighbors-result r [n-samples-fit 11]))
    ("result: X: expected shape (40 3) (n-samples-fit by n-features-in), got (12 3)"
     ,(struct-copy nearest-neighbors-result r [n-samples-fit 40]))
    ("result: X: expected shape (12 2) (n-samples-fit by n-features-in), got (12 3)"
     ,(struct-copy nearest-neighbors-result r [n-features-in 2]))
    ("result: X: expected shape (12 3) (n-samples-fit by n-features-in), got (20 3)"
     ,(struct-copy nearest-neighbors-result r [X X20]))
    ("result: X: expected a float32 device-matrix, got 'X"
     ,(struct-copy nearest-neighbors-result r [X 'X]))
    (,(format "result: X: expected a float32 device-matrix, got ~e" X64)
     ,(struct-copy nearest-neighbors-result r [X X64]))
    (,(format "result: X: expected a float32 device-matrix, got ~e" X-int32)
     ,(struct-copy nearest-neighbors-result r [X X-int32]))))

(test-gpu "a forged result whose X disagrees with its shape is refused before the search"
  (define r (nearest-neighbors-fit (on rows 'float32)))
  (for* ([row (in-list (shape-forgeries r))]
         [query (in-list (queries rows))]
         [search-with (in-list searches)])
    (match-define (list message forged) row)
    (test-case (format "~a~a ~a" (named search-with) message (length query))
      (refused (string-append (named search-with) message) (searching search-with forged query)))))

(test-gpu "a forged result whose metric code is unknown is refused by the shim"
  (define r (nearest-neighbors-fit (on rows 'float32)))
  (define forged (struct-copy nearest-neighbors-result r [effective-metric 'braycurtis]))
  (for ([search-with (in-list searches)])
    (refused (prefixed (named search-with) #rx"metric")
             (lambda () (search-with forged (on rows 'float32))))))

(test-gpu "a forged result is re-validated before the search"
  (define r (nearest-neighbors-fit (on rows 'float32)))
  (for* ([p (in-list '(0.0 +nan.0 3.4028235e38))]
         [query (in-list (queries rows))]
         [search-with (in-list searches)])
    (refused (string-append (named search-with) (p-refused p))
             (searching
              search-with
              (struct-copy nearest-neighbors-result r [effective-metric 'minkowski] [effective-p p])
              query)))
  (define zero-row (nearest-neighbors-fit (on (with-row 3 '(0.0 0.0 0.0)) 'float32)))
  (for ([search-with (in-list searches)])
    (refused (string-append (named search-with)
                            "metric 'haversine: result: expected 2 columns (latitude and longitude "
                            "in radians), got 3")
             (lambda ()
               (search-with (struct-copy nearest-neighbors-result r [effective-metric 'haversine])
                            (on rows 'float32))))
    (refused
     (prefixed (named search-with)
               #rx"^result: row 3: expected a squared norm of at least [^ ]+ under cosine, got 0$")
     (lambda ()
       (search-with (struct-copy nearest-neighbors-result zero-row [effective-metric 'cosine]))))))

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
         [search-with (in-list searches)])
    (match-define (list pattern metric bad) row)
    (refused (prefixed (named search-with) pattern)
             (searching
              search-with
              (struct-copy nearest-neighbors-result r [X (on bad 'float32)] [effective-metric metric])
              query))))

(test-gpu "a forged exact p is searched as its flonum twin"
  (define r (nearest-neighbors-fit (on rows 'float32)))
  (for* ([twins (in-list '((minkowski 3 3.0) (euclidean 2 #f)))]
         [query (in-list (queries rows))])
    (match-define (list metric exact twin) twins)
    (define (searched p)
      (call-with-values
       (searching nearest-neighbors-kneighbors
                  (struct-copy nearest-neighbors-result r [effective-metric metric] [effective-p p])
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

(define (narrowed-searches r Q)
  `((,nearest-neighbors-kneighbors ,(lambda ()
                                      (define-values (D _I) (nearest-neighbors-kneighbors r Q))
                                      (append* (device-matrix->list* D))))
    (,nearest-neighbors-kneighbors-graph
     ,(lambda ()
        (define-values (_indptr _indices data)
          (graph-parts (nearest-neighbors-kneighbors-graph r Q #:mode 'distance)))
        data))))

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
  (for ([row (in-list (narrowed-searches r (on '((0.5000000894079671)) 'float64)))])
    (match-define (list search-with distances) row)
    (match (or-refused distances)
      [(? string? message)
       (check-regexp-match (regexp (string-append "^"
                                                  (regexp-quote (named search-with))
                                                  "X: the sum of \\|x − y\\|\\^p can overflow"))
                           message)]
      [ds
       (for ([d (in-list ds)])
         (check-pred rational? d (format "~a ~a" (named search-with) ds)))])))
