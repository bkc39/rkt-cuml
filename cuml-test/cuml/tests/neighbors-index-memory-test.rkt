#lang racket/base

(require (only-in cuml exn:fail:cuml? native-model-release! native-model-released? with-native-models)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-kneighbors-graph
                  nearest-neighbors-result-index)
         (only-in ffi/unsafe void/reference-sink)
         (only-in racket/format ~r)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-pred check-true)
         (only-in raft device-matrix)
         (only-in raft/private/foreign/memory release-failure-count)
         (only-in raft/private/job executor-threads jobs-live)
         (only-in raft/tests/private/collect collect-until settled-count)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" check-cuml-error raised)
         (only-in "private/linear-data.rkt" on-matrix)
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

(define (one-round i X Q)
  (define r (nearest-neighbors-fit X #:algorithm (list-ref algorithms (modulo i 3)) #:n-neighbors 5))
  (nearest-neighbors-kneighbors r Q)
  (nearest-neighbors-kneighbors r)
  (nearest-neighbors-kneighbors-graph r Q #:mode 'distance)
  (when (even? i)
    (native-model-release! (nearest-neighbors-result-index r))))

(define (refusals X Q)
  (define released (nearest-neighbors-fit X #:algorithm 'ivfflat))
  (native-model-release! (nearest-neighbors-result-index released))
  (define padded (nearest-neighbors-fit X #:algorithm 'ivfpq #:nlist 1000 #:nprobe 1 #:n-neighbors 20))
  (list (lambda () (nearest-neighbors-fit X #:algorithm 'ivfflat #:nlist 1001))
        (lambda () (nearest-neighbors-fit X #:algorithm 'ivfpq #:M 4))
        (lambda () (nearest-neighbors-fit X #:algorithm 'rbc #:metric 'cosine))
        (lambda () (nearest-neighbors-fit (device-matrix 10 4 #:dtype 'float32) #:algorithm 'rbc))
        (lambda () (nearest-neighbors-fit X #:n-bits 9))
        (lambda () (nearest-neighbors-kneighbors released Q))
        (lambda () (nearest-neighbors-kneighbors-graph released))
        (lambda () (nearest-neighbors-kneighbors padded Q))))

(define (refuse-all calls)
  (for* ([thunk (in-list calls)]
         [_ (in-range refusals-per-sample)])
    (check-pred exn:fail:cuml? (raised thunk))))

(test-process-memory
 (format "~a rounds of ivfflat, ivfpq and rbc fits and searches leave device memory flat" rounds)
 (define X (on-matrix (seeded 81 (lambda () (uniform-rows 1000 3))) 'float32))
 (define Q (on-matrix (seeded 82 (lambda () (uniform-rows 100 3))) 'float32))
 (define calls (refusals X Q))
 (for ([i (in-range 6)])
   (one-round i X Q)
   (refuse-all calls))
 (define failures (settled-count release-failure-count))
 (match-define (list base-used base-bytes) (baseline-sample))
 (define live (jobs-live))
 (define threads (executor-threads))
 (define started (current-inexact-milliseconds))
 (define samples
   (for/list ([_ (in-range (quotient rounds sample-every))])
     (for ([i (in-range sample-every)])
       (one-round i X Q))
     (define sample (pool-sample))
     (refuse-all calls)
     (check-equal? (sample-used (pool-sample))
                   (sample-used sample)
                   "a refused call holds no pool memory once it returns")
     sample))
 (void/reference-sink X Q calls)
 (define used (map sample-used samples))
 (define growth (device-growth base-bytes samples))
 (printf "memory: ~a index rounds in ~a s; pool used ~a before, ~a after; device ~a before, ~a after\n"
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
 (check-true (<= growth device-slack)
             (format "this process's device memory grew ~a bytes, past the ~a slack" growth device-slack)))

(test-gpu "a released index is refused by name; a second release returns; with-native-models releases on escape"
  (define X (on-matrix (seeded 83 (lambda () (uniform-rows 200 3))) 'float32))
  (for ([algorithm (in-list algorithms)])
    (define r (nearest-neighbors-fit X #:algorithm algorithm))
    (define index (nearest-neighbors-result-index r))
    (native-model-release! index)
    (native-model-release! index)
    (check-true (native-model-released? index))
    (check-cuml-error 'logic
                      "nearest-neighbors-kneighbors: model: expected a live model, got a released one"
                      (lambda () (nearest-neighbors-kneighbors r X)))
    (check-cuml-error 'logic
                      "nearest-neighbors-kneighbors-graph: model: expected a live model, got a released one"
                      (lambda () (nearest-neighbors-kneighbors-graph r)))
    (define escaped (nearest-neighbors-fit X #:algorithm algorithm))
    (define escaped-index (nearest-neighbors-result-index escaped))
    (let/ec leave
      (with-native-models ([m escaped-index])
        (nearest-neighbors-kneighbors escaped X)
        (leave m)))
    (check-true (native-model-released? escaped-index))))
