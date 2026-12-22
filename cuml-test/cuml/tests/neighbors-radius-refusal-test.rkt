#lang racket/base

(require (only-in cuml native-model-release! with-native-models)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-radius-neighbors-graph
                  nearest-neighbors-result
                  nearest-neighbors-result-X
                  nearest-neighbors-result-index)
         (only-in racket/match match-define)
         (only-in rackunit test-case)
         (only-in raft device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" prefixed)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/neighbors-calls.rkt" call-search message-of on refused search-prefix))

(define rows
  (for/list ([i (in-range 12)])
    (for/list ([j (in-range 3)])
      (+ 0.25 (* 0.5 (modulo (+ (* 7 i) (* 3 j)) 11))))))

(define wide-rows
  (for/list ([row (in-list rows)])
    (cons 0.5 row)))

(define far-rows
  (for/list ([row (in-list rows)])
    (map (lambda (v) (* v 2e10)) row)))

(define haversine-rows
  (for/list ([row (in-list rows)])
    (match-define (list a b _) row)
    (list (* 0.1 a) (* 0.1 b))))

(define who (search-prefix nearest-neighbors-radius-neighbors-graph))

(define (refused-row spec call)
  (define message (message-of spec))
  (test-case (format "~a ~a" spec (length call))
    (refused (if (string? message)
                 (string-append who message)
                 (prefixed who message))
             (lambda () (apply call-search nearest-neighbors-radius-neighbors-graph call)))))

(define (argument-rows dt)
  (define r (nearest-neighbors-fit (on rows dt)))
  (define X (on rows dt))
  (define narrow (on '((1.0 2.0)) dt))
  `(((literal "result: expected a nearest-neighbors-result, got 'r") r)
    ((literal "result: expected a nearest-neighbors-result, got 'r") r ((#:radius . 0)))
    ((literal "X: expected #f or a device-matrix of float32 or float64, got 'X") ,r X ((#:mode . m)))
    ((literal "mode: expected 'connectivity or 'distance, got 'weights") ,r ((#:mode . weights)))
    ((literal "mode: expected 'connectivity or 'distance, got 'weights")
     ,r
     ,X
     ((#:mode . weights) (#:radius . 0)))
    ((radius 0) ,r ,X ((#:radius . 0)))
    ((radius -1) ,r ((#:radius . -1)))
    ((radius +nan.0) ,r ,X ((#:radius . +nan.0)))
    ((radius +inf.0) ,r ,X ((#:radius . +inf.0)))
    ((radius r) ,r ,X ((#:radius . r)))
    ((radius-flonum ,(expt 10 -400)) ,r ,X ((#:radius . ,(expt 10 -400))))
    ((radius-underflows 1e-320) ,r ,X ((#:radius . 1e-320)))
    ((radius-overflows 1e+39) ,r ,X ((#:radius . 1e39)))
    ((radius 0.0) ,(struct-copy nearest-neighbors-result r [radius 0.0]) ,X)
    ((radius 0) ,(struct-copy nearest-neighbors-result r [n-samples-fit 11]) ((#:radius . 0)))
    ((literal "result: X: expected shape (11 3) (n-samples-fit by n-features-in), got (12 3)")
     ,(struct-copy nearest-neighbors-result r [n-samples-fit 11])
     ,narrow)
    ((literal "X: expected 3 columns, got 2") ,r ,narrow)
    ((literal "X: expected 3 columns, got 2") ,r ,(device-matrix 0 2 #:dtype dt))
    ((literal "X: expected at least 1 row, got 0") ,r ,(device-matrix 0 3 #:dtype dt))
    ((radius-metric manhattan) ,(nearest-neighbors-fit (on rows dt) #:metric 'manhattan) ,X)
    ((radius-metric sqeuclidean) ,(nearest-neighbors-fit (on rows dt) #:metric 'sqeuclidean))
    ((radius-metric cosine) ,(nearest-neighbors-fit (on rows dt) #:metric 'cosine) ,X)
    ((literal "X: expected 4 columns, got 3")
     ,(nearest-neighbors-fit (on wide-rows dt) #:metric 'manhattan)
     ,X)
    ((radius-metric manhattan) ,(nearest-neighbors-fit (on wide-rows dt) #:metric 'manhattan))
    ((radius-columns 4) ,(nearest-neighbors-fit (on wide-rows dt)))
    ((padding "3.1e\\+09") ,r ,X ((#:radius . 3.1e9)))
    ((padding "3.1e\\+09") ,r ((#:radius . 3.1e9)))
    ((padding "3e\\+09") ,(nearest-neighbors-fit (on far-rows dt)) ((#:radius . 3e9)))))

(test-gpu "the radius graph refuses its arguments in order, in both dtypes"
  (for* ([dt (in-list dtypes)]
         [row (in-list (argument-rows dt))])
    (match-define (cons spec call) row)
    (refused-row spec call)))

(define (index-of r)
  (nearest-neighbors-result-index r))

(test-gpu "a forged index is refused as kneighbors refuses it, with X and without"
  (define X (on rows 'float32))
  (define other (on (map reverse rows) 'float32))
  (define brute (nearest-neighbors-fit X #:algorithm 'brute))
  (define rbc (nearest-neighbors-fit X #:algorithm 'rbc))
  (define ivfflat (nearest-neighbors-fit X #:algorithm 'ivfflat))
  (define released (nearest-neighbors-fit X #:algorithm 'rbc))
  (native-model-release! (index-of released))
  (with-native-models
   ([rbc-index (index-of rbc)]
    [ivf-index (index-of ivfflat)]
    [other-index (index-of (nearest-neighbors-fit other #:algorithm 'rbc))]
    [haversine-index (index-of (nearest-neighbors-fit (on haversine-rows 'float32)
                                                      #:algorithm 'rbc
                                                      #:metric 'haversine))])
   (define haversine (nearest-neighbors-fit (on haversine-rows 'float32) #:algorithm 'rbc))
   (for* ([row (in-list `(((brute-index ,rbc-index)
                           ,(struct-copy nearest-neighbors-result brute [index rbc-index]))
                          ((not-native #f) ,(struct-copy nearest-neighbors-result rbc [index #f]))
                          ((model-kind rbc ivfflat)
                           ,(struct-copy nearest-neighbors-result rbc [index ivf-index]))
                          ((model-kind ivfflat rbc)
                           ,(struct-copy nearest-neighbors-result ivfflat [index rbc-index]))
                          ((metric-code 13 1)
                           ,(struct-copy nearest-neighbors-result haversine [index haversine-index]))
                          ((other-rows 12 3)
                           ,(struct-copy nearest-neighbors-result rbc [index other-index]))
                          ((released) ,released)))]
          [query? (in-list '(#t #f))])
     (match-define (list spec forged) row)
     (refused-row spec
                  (if query?
                      (list forged (nearest-neighbors-result-X forged))
                      (list forged))))))
