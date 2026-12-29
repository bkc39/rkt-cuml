#lang racket/base

(require (only-in cuml exn:fail:cuml? native-model-release! native-model-released? with-native-models)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-result
                  nearest-neighbors-result-X
                  nearest-neighbors-result-index
                  nearest-neighbors-result?)
         (only-in racket/list take)
         (only-in racket/match match-define)
         (only-in rackunit check-false check-not-false check-pred check-true test-case)
         (only-in raft device-matrix)
         (only-in raft/tests/private/collect drain-finalizers!)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" seeded)
         (only-in "private/cuml-error.rkt" check-cuml-error prefixed raised)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/neighbors-calls.rkt"
                  keyword-call
                  message-of
                  on
                  refused
                  search-prefix
                  searches)
         (only-in "private/neighbors-data.rkt" uniform-rows))

(define base-rows (seeded 31 (lambda () (uniform-rows 40 3))))

(define named-rows
  (hasheq 'base base-rows
          'wide (seeded 32 (lambda () (uniform-rows 40 4)))
          'two (take base-rows 2)
          'one-column (seeded 33 (lambda () (uniform-rows 512 1)))
          'sixteen (seeded 34 (lambda () (uniform-rows 64 16)))
          'query (take base-rows 5)
          'other (seeded 35 (lambda () (uniform-rows 40 3)))))

(define (X-of name dt)
  (if (eq? name 'empty)
      (device-matrix 0 3 #:dtype dt)
      (on (hash-ref named-rows name) dt)))

(define fit-rows
  (list '((count nlist 0) base ((#:nlist . 0)))
        '((count nlist 1.5) base ((#:nlist . 1.5)))
        '((count nlist 2147483648) base ((#:nlist . 2147483648)))
        '((count nprobe 0) base ((#:nprobe . 0)))
        '((count nprobe two) base ((#:nprobe . two)))
        '((count M 0) base ((#:M . 0)))
        '((count M -1) base ((#:M . -1) (#:algorithm . ivfpq)))
        '((n-bits 3) base ((#:n-bits . 3)))
        '((n-bits 9) base ((#:n-bits . 9) (#:algorithm . ivfpq)))
        '((n-bits 8.0) base ((#:n-bits . 8.0)))
        '((n-bits #f) base ((#:n-bits . #f)))
        '((algorithm ivf) base ((#:algorithm . ivf) (#:nlist . 0)))
        '((p 0) base ((#:p . 0) (#:nlist . 0)))
        '((count nlist 0) base ((#:nlist . 0) (#:nprobe . 0) (#:n-bits . 3)))
        '((count nprobe 0) base ((#:nprobe . 0) (#:M . 0) (#:n-bits . 3)))
        '((ivf correlation ivfflat) base ((#:algorithm . ivfflat) (#:metric . correlation)))
        '((ivf correlation ivfpq) base ((#:algorithm . ivfpq) (#:metric . correlation)))
        '((ivf manhattan ivfpq) base ((#:algorithm . ivfpq) (#:metric . manhattan)))
        '((ivf minkowski ivfflat) base ((#:algorithm . ivfflat) (#:metric . minkowski) (#:p . 3)))
        '((ivf haversine ivfflat) base ((#:algorithm . ivfflat) (#:metric . haversine)))
        '((rbc sqeuclidean) base ((#:algorithm . rbc) (#:metric . sqeuclidean)))
        '((rbc manhattan) base ((#:algorithm . rbc) (#:metric . minkowski) (#:p . 1)))
        '((rbc cosine) base ((#:algorithm . rbc) (#:metric . cosine)))
        '((nlist-rows 41 40) base ((#:algorithm . ivfflat) (#:nlist . 41)))
        '((nlist-rows 41 40) base ((#:algorithm . ivfpq) (#:nlist . 41)))
        '((M-columns 4 3) base ((#:algorithm . ivfpq) (#:M . 4)))
        '((haversine-columns 3) base ((#:algorithm . rbc) (#:metric . haversine)))
        '((cosine-columns 1) one-column ((#:algorithm . ivfflat) (#:metric . cosine)))
        '((chosen-codes 2 3 5) base ((#:algorithm . ivfpq) (#:n-bits . 5)))
        '((whole-codes 3 5) base ((#:algorithm . ivfpq) (#:M . 3) (#:n-bits . 5)))
        '((chosen-codes 1 1 6) one-column ((#:algorithm . ivfpq) (#:n-bits . 6)))))

(define order-rows
  (list '((rbc cosine) empty ((#:algorithm . rbc) (#:metric . cosine)))
        '((rbc-columns 4) wide ((#:algorithm . rbc)))
        '((haversine-columns 4) wide ((#:algorithm . rbc) (#:metric . haversine)))
        '((nlist-rows 8 2) two ((#:algorithm . ivfpq) (#:M . 3)))
        '((nlist-rows 8 2) two ((#:algorithm . ivfpq) (#:n-bits . 5)))
        '((M-columns 4 3) base ((#:algorithm . ivfpq) (#:M . 4) (#:n-bits . 5)))
        '((chosen-codes 2 3 5) base ((#:algorithm . ivfpq) (#:n-bits . 5)))
        '((codebook-rows 512 8 8 40) base ((#:algorithm . ivfpq)))
        '((cosine-columns 1) one-column
                             ((#:algorithm . ivfflat) (#:metric . cosine) (#:nlist . 41)))))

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

(test-gpu "the algorithm's metrics are refused before X's shape, and the index's columns after it"
  (refuse-fits order-rows))

(define codebook-rows
  '((4 8 31 32) (4 8 32 #f)
                (5 8 63 64)
                (5 8 64 #f)
                (8 1 511 512)
                (8 8 511 512)
                (8 8 512 #f)
                (8 128 511 512)
                (8 128 512 #f)
                (8 129 255 256)
                (8 129 256 #f)
                (8 129 257 #f)
                (8 129 258 512)
                (8 129 511 512)
                (8 129 512 #f)))

(test-gpu "an ivfpq fit on fewer rows than its codebooks need is refused, in both dtypes"
  (define xs (seeded 36 (lambda () (uniform-rows 512 8))))
  (for* ([dt (in-list dtypes)]
         [row (in-list codebook-rows)])
    (match-define (list bits nlist rows least) row)
    (test-case (format "~a ~a" dt row)
      (define X (on (take xs rows) dt))
      (define (fitted)
        (nearest-neighbors-fit X #:algorithm 'ivfpq #:M 8 #:n-bits bits #:nlist nlist))
      (if least
          (refused (string-append "nearest-neighbors-fit: "
                                  (message-of `(codebook-rows ,least ,bits ,nlist ,rows)))
                   fitted)
          (check-pred nearest-neighbors-result? (fitted))))))

(define accepted-rows
  (list '(base ((#:nlist . 41) (#:M . 9) (#:nprobe . 1000)))
        '(base ((#:algorithm . ivfflat) (#:M . 9) (#:nlist . 40)))
        '(base ((#:algorithm . rbc) (#:nlist . 41) (#:M . 9)))
        '(base ((#:algorithm . ivfflat) (#:metric . minkowski) (#:p . 2)))
        '(base ((#:algorithm . rbc) (#:metric . minkowski) (#:p . 2)))
        '(base ((#:n-bits . 5)))
        '(base ((#:algorithm . ivfflat) (#:n-bits . 5)))
        '(base ((#:algorithm . ivfpq) (#:n-bits . 4)))
        '(base ((#:algorithm . ivfpq) (#:M . 2) (#:n-bits . 4)))
        '(sixteen ((#:algorithm . ivfpq) (#:n-bits . 5)))
        '(one-column ((#:algorithm . ivfpq) (#:n-bits . 8)))
        '(one-column ((#:algorithm . ivfpq) (#:metric . cosine)))
        '(one-column ((#:algorithm . ivfflat) (#:metric . euclidean)))
        '(one-column ((#:algorithm . ivfflat) (#:metric . inner-product)))
        '(one-column ((#:metric . cosine)))))

(test-gpu "index keys an algorithm does not use are checked and then ignored"
  (for ([row (in-list accepted-rows)])
    (match-define (list X kws) row)
    (check-pred nearest-neighbors-result?
                (keyword-call nearest-neighbors-fit kws (X-of X 'float32))
                (format "~a ~a" X kws))))

(define (refuse-searches spec forged)
  (define message (message-of spec))
  (for* ([query (in-list (list (X-of 'query 'float32) #f))]
         [search-with (in-list searches)])
    (define label (if query "query" "self"))
    (test-case (format "~a~a (~a)" (search-prefix search-with) message label)
      (refused (string-append (search-prefix search-with) message)
               (lambda () (search-with forged query))))))

(test-gpu "a result's index is checked against the result before any search"
  (define X (X-of 'base 'float32))
  (define other-rows (X-of 'other 'float32))
  (define ivfflat (nearest-neighbors-fit X #:algorithm 'ivfflat))
  (define brute (nearest-neighbors-fit X #:algorithm 'brute))
  (define rbc (nearest-neighbors-fit X #:algorithm 'rbc))
  (define released (nearest-neighbors-fit X #:algorithm 'ivfflat))
  (native-model-release! (nearest-neighbors-result-index released))
  (with-native-models
   ([ivf-index (nearest-neighbors-result-index ivfflat)]
    [rbc-index (nearest-neighbors-result-index rbc)]
    [fewer
     (nearest-neighbors-result-index (nearest-neighbors-fit (on (take base-rows 39) 'float32)
                                                            #:algorithm 'ivfflat))]
    [narrower
     (nearest-neighbors-result-index (nearest-neighbors-fit (on (map cdr base-rows) 'float32)
                                                            #:algorithm 'ivfflat))]
    [squared
     (nearest-neighbors-result-index
      (nearest-neighbors-fit X #:algorithm 'ivfflat #:metric 'sqeuclidean))]
    [same-shape
     (nearest-neighbors-result-index (nearest-neighbors-fit other-rows #:algorithm 'ivfflat))]
    [rbc-same-shape
     (nearest-neighbors-result-index (nearest-neighbors-fit other-rows #:algorithm 'rbc))]
    [identical (nearest-neighbors-result-index (nearest-neighbors-fit X #:algorithm 'ivfflat))])
   (for ([row
          (in-list
           `(((not-native #f) ,(struct-copy nearest-neighbors-result ivfflat [index #f]))
             ((brute-index ,ivf-index)
              ,(struct-copy nearest-neighbors-result brute [index ivf-index]))
             ((model-kind ivfflat rbc)
              ,(struct-copy nearest-neighbors-result ivfflat [index rbc-index]))
             ((model-kind rbc ivfflat) ,(struct-copy nearest-neighbors-result rbc [index ivf-index]))
             ((index-shape 39 3 40 3) ,(struct-copy nearest-neighbors-result ivfflat [index fewer]))
             ((index-shape 40 2 40 3)
              ,(struct-copy nearest-neighbors-result ivfflat [index narrower]))
             ((metric-code 0 1) ,(struct-copy nearest-neighbors-result ivfflat [index squared]))
             ((metric-code 1 2)
              ,(struct-copy nearest-neighbors-result ivfflat [effective-metric 'cosine]))
             ((other-rows 40 3) ,(struct-copy nearest-neighbors-result ivfflat [index same-shape]))
             ((other-rows 40 3) ,(struct-copy nearest-neighbors-result rbc [index rbc-same-shape]))
             ((other-rows 40 3) ,(struct-copy nearest-neighbors-result ivfflat [index identical]))
             ((released) ,released)))])
     (match-define (list spec forged) row)
     (refuse-searches spec forged))))

(test-gpu "an index keeps the rows it was built on alive, so another fit's rows never take their place"
  (define X (X-of 'base 'float32))
  (define-values (kept held)
    (let ([r (nearest-neighbors-fit X #:algorithm 'ivfflat)])
      (values (nearest-neighbors-result-index r) (make-weak-box (nearest-neighbors-result-X r)))))
  (drain-finalizers!)
  (check-not-false (weak-box-value held) "the index keeps its X alive")
  (define later (nearest-neighbors-fit X #:algorithm 'ivfflat))
  (with-native-models
   ([kept-index kept] [later-index (nearest-neighbors-result-index later)])
   (refuse-searches '(other-rows 40 3)
                    (struct-copy nearest-neighbors-result later [index kept-index]))))

(define release-rows (list '(ivfflat direct) '(ivfpq scoped) '(rbc direct)))

(define (release-by how index)
  (if (eq? how 'direct)
      (native-model-release! index)
      (with-native-models ([m index]) m)))

(test-gpu "releasing an index lets go of its X while the index itself is still held"
  (define X (X-of 'base 'float32))
  (for ([row (in-list release-rows)])
    (match-define (list algorithm how) row)
    (test-case (format "~a ~a" algorithm how)
      (define-values (kept held)
        (let ([r (nearest-neighbors-fit X #:algorithm algorithm #:n-bits 4)])
          (values (nearest-neighbors-result-index r) (make-weak-box (nearest-neighbors-result-X r)))))
      (release-by how kept)
      (drain-finalizers!)
      (check-false (weak-box-value held) "a released index holds no X")
      (check-true (native-model-released? kept)))))

(define (padded? r row width)
  (exn:fail:cuml?
   (raised (lambda ()
             (nearest-neighbors-kneighbors r (on (list row) 'float32) #:n-neighbors width)))))

(define (first-padded r width)
  (for/first ([row (in-list base-rows)]
              [i (in-naturals)]
              #:when (padded? r row width))
    i))

(define (padded-message search-with name row width)
  (prefixed (format "~a~a: row ~a: the probed lists hold " (search-prefix search-with) name row)
            (regexp (format "^[0-9]+ rows, fewer than ~a; raise #:nprobe or lower #:nlist$" width))))

(test-gpu "an IVF row the probed lists cannot fill is refused, naming the row, under every metric"
  (define X (X-of 'base 'float32))
  (for* ([algorithm (in-list '(ivfflat ivfpq))]
         [metric (in-list '(euclidean sqeuclidean cosine inner-product))])
    (define r
      (nearest-neighbors-fit X
                             #:algorithm algorithm
                             #:metric metric
                             #:nlist 40
                             #:n-bits 4
                             #:nprobe 1
                             #:n-neighbors 10))
    (define query-row (first-padded r 10))
    (define self-row (first-padded r 11))
    (check-not-false (and query-row self-row) (format "~a ~a: some row is padded" algorithm metric))
    (for ([search-with (in-list searches)])
      (check-cuml-error 'logic
                        (padded-message search-with "X" query-row 10)
                        (lambda () (search-with r X)))
      (check-cuml-error 'logic
                        (padded-message search-with "result" self-row 11)
                        (lambda () (search-with r))))))
