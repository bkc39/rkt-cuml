#lang racket/base

(require (only-in cuml native-model-release!)
         (only-in cuml/ensemble bytes->forest-model)
         (only-in rackunit check-equal? check-pred check-regexp-match check-true)
         (only-in raft device-vector exn:fail:raft-kind exn:fail:raft?)
         (only-in raft/tests/private/collect drain-finalizers!)
         (only-in raft/unsafe device-array-release!)
         (only-in "private/cuml-error.rkt" raised)
         (only-in "private/device-memory.rkt" call-with-device-allocation device-free-bytes)
         (only-in "private/forest-data.rkt" many-class-forest)
         (only-in "private/forest-referee.rkt" repeated-forest-bytes)
         (only-in "private/process-memory.rkt" test-process-memory))

;; These fill the device, which fails every other process on it, so no gate and
;; no workflow sets the variable.
(define on? (equal? (getenv "CUML_TEST_EXHAUST_GPU") "1"))

(define MiB (* 1024 1024))
(define forest-size (* 256 MiB))
(define room (* 64 MiB))

(define (large-forest-bytes)
  (repeated-forest-bytes (many-class-forest #:leaves 128 #:classes 1024)
                         (quotient forest-size (* 4 128 1024))))

(define (load-and-release! bytes)
  (native-model-release! (bytes->forest-model bytes)))

(cond
  [on?
   (test-process-memory "a load the device has no room for says so, and the next one succeeds"
     (define bytes (large-forest-bytes))
     (load-and-release! bytes)
     (drain-finalizers!)
     (define failure
       (call-with-device-allocation (- (device-free-bytes) room)
                                    (lambda () (raised (lambda () (bytes->forest-model bytes))))))
     (check-pred exn:fail:raft? failure)
     (when (exn:fail:raft? failure)
       (check-equal? (exn:fail:raft-kind failure) 'out-of-memory)
       (check-regexp-match #rx"^bytes->forest-model: " (exn-message failure)))
     (load-and-release! bytes))
   (test-process-memory "a forest loads while raft's pool caches nearly all free device memory"
     (define bytes (large-forest-bytes))
     (load-and-release! bytes)
     (drain-finalizers!)
     (device-array-release! (device-vector (quotient (- (device-free-bytes) room) 4) #:dtype 'int32))
     (check-true (< (device-free-bytes) forest-size))
     (load-and-release! bytes))]
  [else (displayln "off: the tests that fill the GPU; CUML_TEST_EXHAUST_GPU=1 runs them")])
