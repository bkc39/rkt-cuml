#lang racket/base

(require (only-in cuml native-model-release! native-model-released?)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-result-index)
         (only-in racket/list split-at)
         (only-in racket/match match-define)
         (only-in rackunit check-true)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" seeded)
         (only-in "private/cuml-error.rkt" check-cuml-error prefixed)
         (only-in "private/neighbors-calls.rkt" on)
         (only-in "private/neighbors-data.rkt" ivfpq-launch-steps uniform-rows))

(define (launch-fit step seed)
  (match-define (list metric n d nlist) step)
  (define rows (seeded seed (lambda () (uniform-rows n d))))
  (values (nearest-neighbors-fit (on rows 'float32)
                                 #:algorithm 'ivfpq
                                 #:metric metric
                                 #:nlist nlist
                                 #:nprobe nlist
                                 #:n-neighbors 1)
          (on (list (car rows)) 'float32)))

(define launch-failure
  (prefixed
   "nearest-neighbors-kneighbors: "
   #rx"^CUDA error encountered at: .*algorithm_launcher\\.cpp line=50: .*cudaErrorInvalidValue"))

(test-gpu "cuVS fails to launch the fifth of five ivfpq searches; Racket gets a named exn:fail:cuml and can release the index (U-N23)"
  (define-values (launched failing) (split-at ivfpq-launch-steps 4))
  (for ([step (in-list launched)]
        [seed (in-naturals 100)])
    (define-values (r q) (launch-fit step seed))
    (nearest-neighbors-kneighbors r q)
    (native-model-release! (nearest-neighbors-result-index r)))
  (define-values (r q) (launch-fit (car failing) (+ 100 (length launched))))
  (check-cuml-error 'cuda launch-failure (lambda () (nearest-neighbors-kneighbors r q)))
  (define index (nearest-neighbors-result-index r))
  (native-model-release! index)
  (check-true (native-model-released? index)))
