#lang racket/base

(require (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-kneighbors-graph
                  nearest-neighbors-radius-neighbors-graph)
         (only-in racket/function negate)
         (only-in racket/list append* splitf-at)
         (only-in racket/match match)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in "cuml-error.rkt" check-cuml-error))

(provide call-search
         fit-search
         keyword-call
         message-of
         on
         radius-searches
         refused
         search-prefix
         searches)

(define (refused message thunk)
  (check-cuml-error 'logic message thunk))

(define searches (list nearest-neighbors-kneighbors nearest-neighbors-kneighbors-graph))

(define radius-searches (list nearest-neighbors-radius-neighbors-graph))

(define (search-prefix search-with)
  (string-append (symbol->string (object-name search-with)) ": "))

(define (on xs dt)
  (list*->device-matrix xs #:dtype dt))

(define (keyword-call proc kws . args)
  (define sorted (sort kws keyword<? #:key car))
  (keyword-apply proc (map car sorted) (map cdr sorted) args))

(define (call-search search-with fitted . more)
  (define-values (args kws) (splitf-at more (negate pair?)))
  (apply keyword-call search-with (append* kws) fitted args))

(define (fit-search X Q kws #:dtype [dt 'float32])
  (define r (keyword-call nearest-neighbors-fit kws (on X dt)))
  (define-values (D I) (nearest-neighbors-kneighbors r (and Q (on Q dt))))
  (values (device-matrix->list* D) (device-matrix->list* I)))

(define (message-of spec)
  (match spec
    [`(count ,key ,v) (format "~a: expected an exact integer from 1 to 2147483647, got ~e" key v)]
    [`(n-bits ,v) (format "n-bits: expected an exact integer from 4 to 8, got ~e" v)]
    [`(algorithm ,v)
     (format "algorithm: expected 'auto, 'brute, 'ivfflat, 'ivfpq or 'rbc, got '~a" v)]
    [`(p ,v) (format "p: expected a real from 1 to 3.4028234663852886e+38, or +inf.0, got ~a" v)]
    [`(ivf ,metric ,method)
     (format
      "metric: '~a is not supported by '~a; expected 'euclidean, 'sqeuclidean, 'cosine or 'inner-product"
      metric
      method)]
    [`(rbc ,metric)
     (format "metric: '~a is not supported by 'rbc; expected 'euclidean or 'haversine" metric)]
    [`(nlist-rows ,nlist ,rows)
     (format "nlist: expected at most ~a (the rows of X), got ~a" rows nlist)]
    [`(M-columns ,M ,columns) (format "M: expected at most ~a (the columns of X), got ~a" columns M)]
    [`(haversine-columns ,d)
     (format "metric 'haversine: X: expected 2 columns (latitude and longitude in radians), got ~a"
             d)]
    [`(rbc-columns ,d) (format "algorithm 'rbc: X: expected at most 3 columns, got ~a" d)]
    [`(cosine-columns ,d)
     (format "metric 'cosine: algorithm 'ivfflat: X: expected at least 2 columns, got ~a" d)]
    [`(codebook-rows ,least ,bits ,nlist ,rows)
     (format "algorithm 'ivfpq: X: expected at least ~a rows for n-bits ~a and nlist ~a, got ~a"
             least
             bits
             nlist
             rows)]
    [`(whole-codes ,M ,bits) (whole-codes-message M bits)]
    [`(chosen-codes ,pq-dim ,d ,bits)
     (whole-codes-message (format "~a (cuVS's choice for d = ~a)" pq-dim d) bits)]
    [`(not-native ,v) (format "model: expected a native model, got ~e" v)]
    [`(brute-index ,index) (format "result: index: expected #f under 'brute, got ~e" index)]
    [`(model-kind ,expected ,got) (format "model: expected a ~a model, got a ~a model" expected got)]
    [`(index-shape ,rows ,columns ,n ,d)
     (format "result: expected the index's ~a rows of ~a columns, got ~a by ~a" rows columns n d)]
    [`(metric-code ,expected ,got)
     (format "result: expected the index's metric code ~a, got ~a" expected got)]
    [`(other-rows ,n ,d)
     (format "result: expected the rows the index was built on, got other rows of ~a by ~a" n d)]
    ['(released) "model: expected a live model, got a released one"]
    [`(result ,v) (format "result: expected a nearest-neighbors-result, got ~e" v)]
    [`(x ,v) (format "X: expected #f or a device-matrix of float32 or float64, got ~e" v)]
    [`(mode ,v) (format "mode: expected 'connectivity or 'distance, got ~e" v)]
    [`(fitted-shape ,n ,d ,got-n ,got-d)
     (format "result: X: expected shape (~a ~a) (n-samples-fit by n-features-in), got (~a ~a)"
             n
             d
             got-n
             got-d)]
    [`(x-columns ,d ,got) (format "X: expected ~a columns, got ~a" d got)]
    [`(x-rows ,got) (format "X: expected at least 1 row, got ~a" got)]
    [`(radius ,v) (format "radius: expected a positive finite real, got ~e" v)]
    [`(radius-flonum ,v)
     (format "radius: expected a positive real representable as a nonzero flonum, got ~e" v)]
    [`(radius-overflows ,v) (format "radius: ~a overflows float32" v)]
    [`(radius-underflows ,v) (format "radius: ~a rounds to 0 in float32" v)]
    [`(radius-metric ,metric)
     (format "metric: the radius graph searches 'euclidean only, got '~a" metric)]
    [`(radius-columns ,d)
     (format "result: X: expected at most 3 columns for a radius search, got ~a" d)]
    [`(padding ,radius)
     (regexp (format (string-append "^radius: ~a plus the ball cover's rounding allowance [0-9.e+-]+ "
                                    "is at least 3037000448; lower #:radius or centre X$")
                     radius))]
    [`(padded ,k)
     (regexp (format (string-append "^X: row [0-9]+: the probed lists hold [0-9]+ rows, "
                                    "fewer than ~a; raise #:nprobe or lower #:nlist$")
                     k))]))

(define (whole-codes-message M bits)
  (format "M: expected M times n-bits to be a multiple of 8, got ~a times ~a; change #:M or #:n-bits"
          M
          bits))
