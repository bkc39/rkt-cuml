#lang racket/base

(require (only-in cuml native-model-release!)
         (only-in cuml/ensemble bytes->forest-model forest-model-predict)
         (only-in ffi/unsafe void/reference-sink)
         (only-in racket/async-channel async-channel-get async-channel-put make-async-channel)
         (only-in racket/list range)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-not-false check-true)
         (only-in raft device-matrix->list* gather list*->device-matrix list->device-vector)
         (only-in raft/private/job jobs-live)
         (only-in raft/tests/private/collect collect-until)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in raft/unsafe device-array-release!)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/forest-data.rkt" chain-tree many-class-forest)
         (only-in "private/forest-referee.rkt" make-host-forest repeated-forest-bytes)
         (only-in "private/process-memory.rkt"
                  baseline-sample
                  device-growth
                  pool-sample
                  sample-used
                  test-process-memory))

(define MiB (* 1024 1024))

;; Long enough walks, or wide enough sums, that a prediction can be caught.
(define (deep-forest)
  (bytes->forest-model (repeated-forest-bytes (make-host-forest (list (chain-tree 127))) 4096)))
(define (wide-forest)
  (bytes->forest-model (repeated-forest-bytes (many-class-forest #:leaves 128 #:classes 1024) 64)))

(define (rows-from start n)
  (for/list ([i (in-range start (+ start n))])
    (list (exact->inexact (modulo i 140)))))
(define (rows-of n)
  (list*->device-matrix (rows-from 0 n) #:dtype 'float32))

(define (start-prediction m X)
  (check-true (collect-until (lambda () (zero? (jobs-live)))))
  (define outcome (make-async-channel))
  (define caller
    (thread (lambda ()
              (define answer
                (with-handlers ([exn:fail? exn-message])
                  (forest-model-predict m X)))
              (async-channel-put outcome answer))))
  (check-true (let wait ()
                (cond
                  [(positive? (jobs-live)) (thread-running? caller)]
                  [(thread-dead? caller) #f]
                  [else
                   (sleep)
                   (wait)]))
              "the prediction's job is live")
  (values caller outcome))

(define released "forest-model-predict: model: expected a live model, got a released one")

;; The job is live before it holds the model, so the interruption waits for the
;; GPU to be at work, and a release that still comes first is a refusal.
(define (outcome-after m X interrupt!)
  (define alone (device-matrix->list* (forest-model-predict m X)))
  (define-values (_caller outcome) (start-prediction m X))
  (sleep 0.05)
  (define (check-running)
    (check-equal? (sync/timeout 0 outcome) #f "the prediction is still running"))
  (check-running)
  (interrupt! check-running)
  (define answer (async-channel-get outcome))
  (values alone
          (if (string? answer)
              answer
              (device-matrix->list* answer))))

;; The caller thread has a stream of its own, so the new matrix does not wait for
;; the prediction.
(test-gpu "an X released during a prediction is read to its end, whatever is allocated next"
  (define m (deep-forest))
  (define X (rows-of 200000))
  (define others (rows-from 70 200000))
  (define-values (alone answer)
    (outcome-after m
                   X
                   (lambda (check-running)
                     (device-array-release! X)
                     (list*->device-matrix others #:dtype 'float32)
                     (check-running))))
  (check-equal? answer alone)
  (native-model-release! m))

(test-gpu "a model released during a prediction gives the whole answer or a refusal, then only refuses"
  (define m (deep-forest))
  (define X (rows-of 200000))
  (define-values (alone answer)
    (outcome-after m X (lambda (_check-running) (native-model-release! m))))
  (check-not-false (member answer (list alone released)))
  (check-cuml-error 'logic released (lambda () (forest-model-predict m X))))

(define (check-kills make-forest rows)
  (define X (rows-of rows))
  (define some-rows (list->device-vector (range 0 rows 997) #:dtype 'int64))
  (define (answers m)
    (device-matrix->list* (gather (forest-model-predict m X) some-rows)))
  (define unharmed (make-forest))
  (define expected (answers unharmed))
  (native-model-release! unharmed)
  (match-define (list used bytes-before) (baseline-sample))
  (for ([_ (in-range 3)])
    (define m (make-forest))
    (define-values (caller _outcome) (start-prediction m X))
    (kill-thread caller)
    (check-true (collect-until (lambda () (zero? (jobs-live)))))
    (check-equal? (answers m) expected)
    (native-model-release! m))
  (define sample (pool-sample))
  (check-equal? (sample-used sample) used)
  (check-true (<= (device-growth bytes-before (list sample)) (* 256 MiB)))
  (void/reference-sink X some-rows))

(test-process-memory "a thread killed during a prediction leaves no job, no memory and a live model"
  (check-kills deep-forest 200000)
  (check-kills wide-forest 10000))
