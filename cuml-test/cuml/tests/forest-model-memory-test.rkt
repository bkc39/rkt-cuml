#lang racket/base

(require (only-in cuml native-model-release!)
         (only-in cuml/core/private/model native-model-opaque-bytes)
         (only-in cuml/ensemble
                  bytes->forest-model
                  forest-model->bytes
                  forest-model-leaf-ids
                  forest-model-predict
                  forest-model-predict-per-tree)
         (only-in cuml/ensemble/private/host-bytes host-bytes->uint64 with-host-bytes)
         (only-in cuml/ensemble/private/native cuml-ensemble-bytes-length)
         (only-in ffi/unsafe _pointer _uintptr cast cpointer-push-tag! void/reference-sink)
         (only-in racket/match match match-define)
         (only-in rackunit check-equal? check-pred check-true)
         (only-in raft list*->device-matrix)
         (only-in raft/private/foreign/memory release-failure-count)
         (only-in raft/private/job jobs-live)
         (only-in raft/tests/private/collect collect-until settled-count)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" raised)
         (only-in "private/device-memory.rkt" process-device-bytes)
         (only-in "private/forest-data.rkt" many-class-forest)
         (only-in "private/forest-referee.rkt" repeated-forest-bytes)
         (only-in "private/process-memory.rkt"
                  baseline-sample
                  device-growth
                  pool-sample
                  sample-used
                  test-process-memory))

(define MiB (* 1024 1024))
(define classes 1024)
(define leaves-per-tree 128)
(define tree-bytes (* 4 classes leaves-per-tree))
(define bench (many-class-forest #:leaves leaves-per-tree #:classes classes))

(define (forest-bytes MiBs)
  (repeated-forest-bytes bench (quotient (* MiBs MiB) tree-bytes)))

(define rounds 300)
(define sample-every 100)

(test-process-memory "300 loads, predictions, dumps, releases and refusals leave device memory flat"
  (define bytes (forest-bytes 2))
  (define cut (subbytes bytes 0 (sub1 (bytes-length bytes))))
  (define X (list*->device-matrix '((0) (50) (200)) #:dtype 'float32))
  (define (one-round i)
    (define m (bytes->forest-model bytes))
    (forest-model-predict m X)
    (forest-model-predict-per-tree m X)
    (forest-model-leaf-ids m X)
    (forest-model->bytes m)
    (raised (lambda () (bytes->forest-model cut)))
    (unless (zero? (modulo i 10))
      (native-model-release! m)))
  (for ([i (in-range 1 5)])
    (one-round i))
  (define failures (settled-count release-failure-count))
  (match-define (list used bytes-before) (baseline-sample))
  (define live (jobs-live))
  (define samples
    (for/list ([_ (in-range (quotient rounds sample-every))])
      (for ([i (in-range sample-every)])
        (one-round i))
      (pool-sample)))
  (define growth (device-growth bytes-before samples))
  (printf "memory: ~a forest rounds grew the process by ~a bytes\n" rounds growth)
  (for ([sample (in-list samples)])
    (check-equal? (sample-used sample) used))
  (check-true (<= growth (* 8 MiB)) (format "device memory grew ~a bytes" growth))
  (check-equal? (- (release-failure-count) failures) 0)
  (check-true (collect-until (lambda () (= (jobs-live) live)))))

(test-process-memory "releasing a 512 MiB forest gives at least 90% of it back to the device"
  (define size (* 512 MiB))
  (define bytes (forest-bytes 512))
  (native-model-release! (bytes->forest-model (forest-bytes 1)))
  (define m (bytes->forest-model bytes))
  (check-true (>= (native-model-opaque-bytes m) size))
  (define held (process-device-bytes))
  (native-model-release! m)
  (define returned (- held (process-device-bytes)))
  (printf "memory: a release returned ~a of ~a bytes\n" returned size)
  (check-true (>= returned (* 9/10 size)) (format "returned ~a of ~a bytes" returned size)))

(test-process-memory "unreleased forests are collected under GC pressure alone"
  (define bytes (forest-bytes 64))
  (native-model-release! (bytes->forest-model bytes))
  (define start (process-device-bytes))
  (define peak
    (for/fold ([peak 0]) ([_ (in-range 40)])
      (bytes->forest-model bytes)
      (max peak (- (process-device-bytes) start))))
  (printf "memory: 40 dropped 64 MiB forests peaked at ~a MiB\n" (quotient peak MiB))
  (check-true (<= peak (* 1024 MiB)) (format "peak growth ~a bytes" peak))
  (check-true (collect-until (lambda () (<= (- (process-device-bytes) start) (* 8 MiB))))))

(test-process-memory "a thread killed during a load leaves no job and no device memory behind"
  (define bytes (forest-bytes 64))
  (native-model-release! (bytes->forest-model bytes))
  (match-define (list used bytes-before) (baseline-sample))
  (define live (jobs-live))
  (for ([_ (in-range 5)])
    (define victim (thread (lambda () (bytes->forest-model bytes))))
    (check-true (let wait ()
                  (cond
                    [(> (jobs-live) live) (thread-running? victim)]
                    [(thread-dead? victim) #f]
                    [else
                     (sleep)
                     (wait)]))
                "the kill comes while the load's job is live")
    (kill-thread victim)
    (check-true (collect-until (lambda () (= (jobs-live) live)))))
  (define sample (pool-sample))
  (check-equal? (sample-used sample) used)
  (check-true (<= (device-growth bytes-before (list sample)) (* 8 MiB)))
  (native-model-release! (bytes->forest-model bytes)))

(define (retained? address)
  (define handle (cast address _uintptr _pointer))
  (cpointer-push-tag! handle 'cuml-ensemble-bytes)
  (define-values (status _length) (cuml-ensemble-bytes-length handle))
  (zero? status))

(test-gpu "a killed thread leaks no host bytes"
  (define address (make-channel))
  (define victim
    (thread (lambda ()
              (with-host-bytes #:who 'victim ([held (* 64 MiB)])
                (channel-put address (host-bytes->uint64 held))
                (sync never-evt)
                (void/reference-sink held)))))
  (define at (channel-get address))
  (check-true (retained? at))
  (kill-thread victim)
  (check-true (collect-until (lambda () (not (retained? at))))))
