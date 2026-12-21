#lang racket/base

(require (only-in cuml native-model-release!)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-result
                  nearest-neighbors-result-index
                  nearest-neighbors-result?)
         (only-in racket/dict in-dict)
         (only-in racket/list take)
         (only-in racket/match match-define)
         (only-in rackunit check-pred test-case)
         (only-in raft device-matrix list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" check-cuml-error prefixed)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/neighbors-calls.rkt"
                  call-search
                  keyword-call
                  refused
                  search-prefix
                  searches)
         (only-in "private/neighbors-data.rkt" seeded uniform-rows))

(define rows (seeded 31 (lambda () (uniform-rows 40 3))))

(define wide-rows (seeded 32 (lambda () (uniform-rows 40 4))))

(define (on xs dt)
  (list*->device-matrix xs #:dtype dt))

(define count-refused "expected an exact integer from 1 to 2147483647, got")

(define ivf-metrics "expected 'euclidean, 'sqeuclidean, 'cosine or 'inner-product")

(define fit-rows
  `((,(format "nlist: ~a 0" count-refused) (#:nlist . 0))
    (,(format "nlist: ~a 1.5" count-refused) (#:nlist . 1.5))
    (,(format "nlist: ~a 2147483648" count-refused) (#:nlist . 2147483648))
    (,(format "nprobe: ~a 0" count-refused) (#:nprobe . 0))
    (,(format "nprobe: ~a 'two" count-refused) (#:nprobe . two))
    (,(format "M: ~a 0" count-refused) (#:M . 0))
    (,(format "M: ~a -1" count-refused) (#:M . -1) (#:algorithm . ivfpq))
    ("n-bits: expected an integer from 4 to 8, got 3" (#:n-bits . 3))
    ("n-bits: expected an integer from 4 to 8, got 9" (#:n-bits . 9) (#:algorithm . ivfpq))
    ("n-bits: expected an integer from 4 to 8, got 8.0" (#:n-bits . 8.0))
    ("n-bits: expected an integer from 4 to 8, got #f" (#:n-bits . #f))
    ("algorithm: expected 'auto, 'brute, 'ivfflat, 'ivfpq or 'rbc, got 'ivf" (#:algorithm . ivf)
                                                                             (#:nlist . 0))
    ("p: expected a real from 1 to 3.4028234663852886e+38, or +inf.0, got 0" (#:p . 0) (#:nlist . 0))
    (,(format "nlist: ~a 0" count-refused) (#:nlist . 0) (#:nprobe . 0) (#:n-bits . 3))
    (,(format "nprobe: ~a 0" count-refused) (#:nprobe . 0) (#:M . 0) (#:n-bits . 3))
    (,(format "metric: 'correlation is not supported by 'ivfflat; ~a" ivf-metrics)
     (#:algorithm . ivfflat)
     (#:metric . correlation))
    (,(format "metric: 'correlation is not supported by 'ivfpq; ~a" ivf-metrics)
     (#:algorithm . ivfpq)
     (#:metric . correlation))
    (,(format "metric: 'manhattan is not supported by 'ivfpq; ~a" ivf-metrics) (#:algorithm . ivfpq)
                                                                               (#:metric . manhattan))
    (,(format "metric: 'minkowski is not supported by 'ivfflat; ~a" ivf-metrics)
     (#:algorithm . ivfflat)
     (#:metric . minkowski)
     (#:p . 3))
    (,(format "metric: 'haversine is not supported by 'ivfflat; ~a" ivf-metrics)
     (#:algorithm . ivfflat)
     (#:metric . haversine))
    ("metric: 'sqeuclidean is not supported by 'rbc; expected 'euclidean or 'haversine"
     (#:algorithm . rbc)
     (#:metric . sqeuclidean))
    ("metric: 'manhattan is not supported by 'rbc; expected 'euclidean or 'haversine"
     (#:algorithm . rbc)
     (#:metric . minkowski)
     (#:p . 1))
    ("metric: 'cosine is not supported by 'rbc; expected 'euclidean or 'haversine" (#:algorithm . rbc)
                                                                                   (#:metric .
                                                                                             cosine))
    ("nlist: expected at most 40 (the rows of X), got 41" (#:algorithm . ivfflat) (#:nlist . 41))
    ("nlist: expected at most 40 (the rows of X), got 41" (#:algorithm . ivfpq) (#:nlist . 41))
    ("M: expected at most 3 (the columns of X), got 4" (#:algorithm . ivfpq) (#:M . 4))
    ("metric 'haversine: X: expected 2 columns (latitude and longitude in radians), got 3"
     (#:algorithm . rbc)
     (#:metric . haversine))))

(define (fit-with dt kws [X-rows rows])
  (lambda () (keyword-call nearest-neighbors-fit kws (on X-rows dt))))

(test-gpu "the index keys and the algorithm's metrics are refused in order, in both dtypes"
  (for* ([dt (in-list dtypes)]
         [row (in-list fit-rows)])
    (test-case (format "~a ~a" dt (car row))
      (refused (string-append "nearest-neighbors-fit: " (car row)) (fit-with dt (cdr row))))))

(test-gpu "the algorithm's metrics are refused before X's shape, and 'rbc's columns after it"
  (for ([dt (in-list dtypes)])
    (refused
     "nearest-neighbors-fit: metric: 'cosine is not supported by 'rbc; expected 'euclidean or 'haversine"
     (lambda ()
       (nearest-neighbors-fit (device-matrix 0 3 #:dtype dt) #:algorithm 'rbc #:metric 'cosine)))
    (refused "nearest-neighbors-fit: algorithm 'rbc: X: expected at most 3 columns, got 4"
             (fit-with dt '((#:algorithm . rbc)) wide-rows))
    (refused
     "nearest-neighbors-fit: metric 'haversine: X: expected 2 columns (latitude and longitude in radians), got 4"
     (fit-with dt '((#:algorithm . rbc) (#:metric . haversine)) wide-rows))
    (refused "nearest-neighbors-fit: nlist: expected at most 2 (the rows of X), got 8"
             (fit-with dt '((#:algorithm . ivfpq) (#:M . 3)) (take rows 2)))))

(test-gpu "index keys an algorithm does not use are checked and then ignored"
  (for ([kws (in-list '(((#:nlist . 41) (#:M . 9) (#:nprobe . 1000))
                        ((#:algorithm . ivfflat) (#:M . 9) (#:nlist . 40))
                        ((#:algorithm . rbc) (#:nlist . 41) (#:M . 9))
                        ((#:algorithm . ivfflat) (#:metric . minkowski) (#:p . 2))
                        ((#:algorithm . rbc) (#:metric . minkowski) (#:p . 2))))])
    (check-pred nearest-neighbors-result? ((fit-with 'float32 kws)) (format "~a" kws))))

(define (forgeries)
  (define X (on rows 'float32))
  (define ivfflat (nearest-neighbors-fit X #:algorithm 'ivfflat))
  (define brute (nearest-neighbors-fit X #:algorithm 'brute))
  (define rbc (nearest-neighbors-fit X #:algorithm 'rbc))
  (define index-of
    (make-keyword-procedure (lambda (kws vs X)
                              (nearest-neighbors-result-index
                               (keyword-apply nearest-neighbors-fit kws vs (list X))))))
  (define fewer (index-of (on (take rows 39) 'float32) #:algorithm 'ivfflat))
  (define narrower (index-of (on (map cdr rows) 'float32) #:algorithm 'ivfflat))
  (define squared (index-of X #:algorithm 'ivfflat #:metric 'sqeuclidean))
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

(define (padded-message search-with name width)
  (prefixed (format "~a~a: row 0: the probed lists hold " (search-prefix search-with) name)
            (regexp (format "^[0-9]+ rows, fewer than ~a; raise #:nprobe or lower #:nlist$" width))))

(test-gpu "an IVF row the probed lists cannot fill is refused, naming the row"
  (define X (on rows 'float32))
  (for* ([algorithm (in-list '(ivfflat ivfpq))]
         [search-with (in-list searches)])
    (define r (nearest-neighbors-fit X #:algorithm algorithm #:nlist 40 #:nprobe 1 #:n-neighbors 10))
    (check-cuml-error 'logic (padded-message search-with "X" 10) (lambda () (search-with r X)))
    (check-cuml-error 'logic (padded-message search-with "result" 11) (lambda () (search-with r)))))
