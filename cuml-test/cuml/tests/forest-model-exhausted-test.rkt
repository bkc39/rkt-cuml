#lang racket/base

(require (only-in cuml native-model-release!)
         (only-in cuml/ensemble bytes->forest-model)
         (only-in rackunit check-equal? check-true)
         (only-in raft device-vector exn:fail:raft-kind)
         (only-in raft/tests/private/collect drain-finalizers!)
         (only-in raft/unsafe device-array-release!)
         (only-in "private/cuml-error.rkt" raised)
         (only-in "private/device-memory.rkt" call-with-device-allocation device-free-bytes)
         (only-in "private/forest-data.rkt" many-class-forest)
         (only-in "private/forest-referee.rkt" repeated-forest-bytes)
         (only-in "private/process-memory.rkt" test-process-memory))

(define MiB (* 1024 1024))
(define forest-size (* 256 MiB))
(define room (* 64 MiB))

(define bytes
  (repeated-forest-bytes (many-class-forest #:leaves 128 #:classes 1024)
                         (quotient forest-size (* 4 128 1024))))

(define (load-and-release!)
  (native-model-release! (bytes->forest-model bytes)))

(test-process-memory "a load the device has no room for says so, and the next one succeeds"
  (load-and-release!)
  (drain-finalizers!)
  (define failure
    (call-with-device-allocation (- (device-free-bytes) room)
                                 (lambda () (raised (lambda () (bytes->forest-model bytes))))))
  (check-equal? (exn:fail:raft-kind failure) 'out-of-memory)
  (check-true (regexp-match? #rx"^bytes->forest-model: " (exn-message failure)))
  (load-and-release!))

(test-process-memory "a forest loads while raft's pool caches nearly all free device memory"
  (load-and-release!)
  (drain-finalizers!)
  (device-array-release! (device-vector (quotient (- (device-free-bytes) room) 4) #:dtype 'int32))
  (check-true (< (device-free-bytes) forest-size))
  (load-and-release!))
