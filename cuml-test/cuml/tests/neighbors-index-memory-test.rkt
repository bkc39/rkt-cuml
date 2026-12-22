#lang racket/base

(require (only-in cuml native-model-release! native-model-released? with-native-models)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-kneighbors-graph
                  nearest-neighbors-result-index)
         (only-in ffi/unsafe void/reference-sink)
         (only-in racket/format ~r)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-true)
         (only-in raft device-matrix)
         (only-in raft/private/foreign/memory release-failure-count)
         (only-in raft/private/job executor-threads jobs-live)
         (only-in raft/tests/private/collect collect-until settled-count)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" prefixed)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/neighbors-calls.rkt" call-search refused search-prefix searches)
         (only-in "private/neighbors-data.rkt" seeded uniform-rows)
         (only-in "private/process-memory.rkt"
                  baseline-sample
                  device-growth
                  device-slack
                  pool-sample
                  sample-bytes
                  sample-used
                  test-process-memory))

(define rounds 300)
(define sample-every 100)
(define refusals-per-sample 20)
(define algorithms '(ivfflat ivfpq rbc))
(define fitted-rows 1000)
(define past-rbc-root (add1 (integer-sqrt fitted-rows)))
(define past-ivf-sort 300)

(define (one-round algorithm i X Q)
  (define r (nearest-neighbors-fit X #:algorithm algorithm #:n-neighbors 5))
  (nearest-neighbors-kneighbors r Q)
  (nearest-neighbors-kneighbors r)
  (nearest-neighbors-kneighbors-graph r Q #:mode 'distance)
  (define full-probe
    (if (eq? algorithm 'rbc)
        r
        (nearest-neighbors-fit X #:algorithm algorithm #:nprobe 8)))
  (nearest-neighbors-kneighbors full-probe
                                Q
                                #:n-neighbors (if (eq? algorithm 'rbc) past-rbc-root past-ivf-sort))
  (when (even? i)
    (native-model-release! (nearest-neighbors-result-index r))))

(define refusals
  (list
   '(fit "nlist: expected at most 1000 (the rows of X), got 1001"
         X
         ((#:algorithm . ivfflat) (#:nlist . 1001)))
   '(fit "M: expected at most 3 (the columns of X), got 4" X ((#:algorithm . ivfpq) (#:M . 4)))
   '(fit "M: expected M times n-bits to be a multiple of 8, got 2 (cuVS's choice for d = 3) times 5; change #:M or #:n-bits"
         X
         ((#:algorithm . ivfpq) (#:n-bits . 5)))
   '(fit "metric: 'cosine is not supported by 'rbc; expected 'euclidean or 'haversine"
         X
         ((#:algorithm . rbc) (#:metric . cosine)))
   '(fit "algorithm 'rbc: X: expected at most 3 columns, got 4" wide ((#:algorithm . rbc)))
   '(fit "n-bits: expected an exact integer from 4 to 8, got 9" X ((#:n-bits . 9)))
   '(kneighbors "model: expected a live model, got a released one" released Q)
   '(graph "model: expected a live model, got a released one" released)
   '(kneighbors #rx"^X: row [0-9]+: the probed lists hold [0-9]+ rows, fewer than 20; raise #:nprobe or lower #:nlist$"
                padded
                Q)))

(define (refusal-values X Q)
  (define released (nearest-neighbors-fit X #:algorithm 'ivfflat))
  (native-model-release! (nearest-neighbors-result-index released))
  (hasheq 'X X
          'Q Q
          'wide (device-matrix 10 4 #:dtype 'float32)
          'released released
          'padded (nearest-neighbors-fit X
                                         #:algorithm 'ivfpq
                                         #:nlist 1000
                                         #:nprobe 1
                                         #:n-neighbors 20)))

(define procedures
  (hasheq 'fit nearest-neighbors-fit
          'kneighbors nearest-neighbors-kneighbors
          'graph nearest-neighbors-kneighbors-graph))

(define (expected-message search-with message)
  (define prefix (search-prefix search-with))
  (if (regexp? message)
      (prefixed prefix message)
      (string-append prefix message)))

(define (refuse-all named)
  (for* ([row (in-list refusals)]
         [_ (in-range refusals-per-sample)])
    (match-define (list* procedure message args) row)
    (define search-with (hash-ref procedures procedure))
    (define values-of (map (lambda (a) (hash-ref named a a)) args))
    (refused (expected-message search-with message)
             (lambda () (apply call-search search-with values-of)))))

(test-process-memory (format
                      "~a rounds of ivfflat, ivfpq and rbc fits and searches leave device memory flat"
                      rounds)
  (define X (on-matrix (seeded 81 (lambda () (uniform-rows fitted-rows 3))) 'float32))
  (define Q (on-matrix (seeded 82 (lambda () (uniform-rows 100 3))) 'float32))
  (define named (refusal-values X Q))
  (for ([i (in-range 6)]
        [algorithm (in-cycle algorithms)])
    (one-round algorithm i X Q)
    (refuse-all named))
  (define failures (settled-count release-failure-count))
  (match-define (list base-used base-bytes) (baseline-sample))
  (define live (jobs-live))
  (define threads (executor-threads))
  (define started (current-inexact-milliseconds))
  (define samples
    (for/list ([_ (in-range (quotient rounds sample-every))])
      (for ([i (in-range sample-every)]
            [algorithm (in-cycle algorithms)])
        (one-round algorithm i X Q))
      (define sample (pool-sample))
      (refuse-all named)
      (check-equal? (sample-used (pool-sample))
                    (sample-used sample)
                    "a refused call holds no pool memory once it returns")
      sample))
  (void/reference-sink X Q named)
  (define used (map sample-used samples))
  (define growth (device-growth base-bytes samples))
  (printf
   "memory: ~a index rounds in ~a s; pool used ~a before, ~a after; device ~a before, ~a after\n"
   rounds
   (~r (/ (- (current-inexact-milliseconds) started) 1000.0) #:precision 1)
   base-used
   used
   base-bytes
   (map sample-bytes samples))
  (check-equal? (- (release-failure-count) failures) 0)
  (check-true (collect-until (lambda () (= (jobs-live) live))))
  (check-true (<= (executor-threads) (add1 threads)))
  (for ([u (in-list used)])
    (check-equal? u base-used "pool use returns to the baseline after a collection"))
  (check-true
   (<= growth device-slack)
   (format "this process's device memory grew ~a bytes, past the ~a slack" growth device-slack)))

(test-gpu "a released index is refused by name; a second release returns; with-native-models releases on escape"
  (define X (on-matrix (seeded 83 (lambda () (uniform-rows 200 3))) 'float32))
  (for ([algorithm (in-list algorithms)])
    (define r (nearest-neighbors-fit X #:algorithm algorithm))
    (define index (nearest-neighbors-result-index r))
    (native-model-release! index)
    (native-model-release! index)
    (check-true (native-model-released? index))
    (for* ([search-with (in-list searches)]
           [query (in-list (list X #f))])
      (refused (string-append (search-prefix search-with)
                              "model: expected a live model, got a released one")
               (lambda () (search-with r query))))
    (define escaped (nearest-neighbors-fit X #:algorithm algorithm))
    (define escaped-index (nearest-neighbors-result-index escaped))
    (let/ec leave
      (with-native-models ([m escaped-index]) (nearest-neighbors-kneighbors escaped X) (leave m)))
    (check-true (native-model-released? escaped-index))))
