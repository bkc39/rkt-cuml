#lang racket/base

(require (only-in cuml native-model-release!)
         (only-in cuml/ensemble
                  bytes->forest-model
                  forest-model-leaf-ids
                  forest-model-predict
                  forest-model-predict-per-tree)
         (only-in racket/dict in-dict)
         (only-in rackunit check-equal? test-case)
         (only-in raft device-matrix list*->device-matrix)
         (only-in raft/tests/private/collect drain-finalizers!)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in raft/tests/private/probe probe-pool-used)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/device-memory.rkt" process-device-bytes)
         (only-in "private/forest-answers.rkt" answers-leaf-ids predicted)
         (only-in "private/forest-data.rkt" small-forest)
         (only-in "private/forest-predict-referee.rkt" referee-leaf-ids)
         (only-in "private/forest-referee.rkt" host-forest->bytes make-host-forest split)
         (only-in "private/process-memory.rkt" test-process-memory))

(define predictions
  (list (cons "forest-model-predict" forest-model-predict)
        (cons "forest-model-predict-per-tree" forest-model-predict-per-tree)
        (cons "forest-model-leaf-ids" forest-model-leaf-ids)))

(define (load-small dtype)
  (bytes->forest-model (host-forest->bytes (small-forest dtype))))

(define (check-refused message m X)
  (for ([(name predict) (in-dict predictions)])
    (test-case (format "~a: ~a" name message)
      (check-cuml-error 'logic (string-append name ": " message) (lambda () (predict m X))))))

(define (check-X-refused m)
  (define d (device-matrix 2 2 #:dtype 'float64))
  (define i (device-matrix 2 2 #:dtype 'int32))
  (for ([X (in-list (list '((1.0 2.0)) d i))])
    (check-refused (format "X: expected a device-matrix of float32, got ~e" X) m X))
  (check-refused "X: expected 2 columns, got 3" m (device-matrix 2 3 #:dtype 'float32))
  (check-refused "X: expected row-major, got col-major 5x2"
                 m
                 (device-matrix 5 2 #:dtype 'float32 #:layout 'col-major))
  (check-refused "X: expected at least 1 row, got 0" m (device-matrix 0 2 #:dtype 'float32)))

(test-gpu "an X that does not fit the forest is refused by what does not fit"
  (define m (load-small 'float32))
  (check-X-refused m)
  (native-model-release! m)
  (define m64 (load-small 'float64))
  (define X (device-matrix 2 2 #:dtype 'float32))
  (check-refused (format "X: expected a device-matrix of float64, got ~e" X) m64 X)
  (native-model-release! m64))

(test-gpu "what is not a live forest-model does not predict"
  (define X (list*->device-matrix '((1 2)) #:dtype 'float32))
  (check-refused (format "model: expected a forest-model, got ~e" X) X X)
  (define m (load-small 'float32))
  (native-model-release! m)
  (check-refused "model: expected a live model, got a released one" m X))

(define (stump op threshold missing)
  (split 0 op threshold missing 1 2))

(define (infinity-refusal row column)
  (format (string-append "X: row ~a, column ~a: expected less than +inf, as this forest splits at "
                         "+inf and nvForest sends +inf the wrong way there; pass NaN for a missing "
                         "value")
          row
          column))

(test-gpu "a forest that splits at +inf refuses an X with +inf and takes every other value"
  (for* ([dtype (in-list '(float32 float64))]
         [op (in-list '(<= >))])
    (define f
      (make-host-forest (list (stump op +inf.0 'left) (stump op +inf.0 'right))
                        #:dtype dtype
                        #:n-features 2))
    (define m (bytes->forest-model (host-forest->bytes f)))
    (define X '((0.0 -inf.0) (-inf.0 +nan.0) (+nan.0 0.0) (1e30 0.0)))
    (check-equal? (answers-leaf-ids (predicted f X)) (referee-leaf-ids f X))
    (define infinite (append X '((0.0 +inf.0) (+inf.0 0.0))))
    (check-refused (infinity-refusal 4 1) m (list*->device-matrix infinite #:dtype dtype))
    (native-model-release! m)))

(test-gpu "a double that would narrow to +inf is refused by its dtype"
  (define f (make-host-forest (list (stump '<= +inf.0 'left)) #:dtype 'float32))
  (define m (bytes->forest-model (host-forest->bytes f)))
  (define X (list*->device-matrix '((1e300)) #:dtype 'float64))
  (check-refused (format "X: expected a device-matrix of float32, got ~e" X) m X)
  (native-model-release! m))

(test-gpu "a forest that sends +inf the right way takes it"
  (for ([dtype (in-list '(float32 float64))])
    (define f
      (make-host-forest (list (stump '< +inf.0 'left)
                              (stump '>= +inf.0 'right)
                              (stump '<= -inf.0 'left)
                              (stump '> 1 'right))
                        #:dtype dtype))
    (define X '((+inf.0) (-inf.0) (+nan.0) (2.0)))
    (check-equal? (answers-leaf-ids (predicted f X)) (referee-leaf-ids f X))))

(test-process-memory "a refused prediction leaves this process's device memory as it was"
  (define m (load-small 'float32))
  (check-X-refused m)
  (drain-finalizers!)
  (define held (process-device-bytes))
  (define used (probe-pool-used 0))
  (for ([_ (in-range 20)])
    (check-X-refused m))
  (drain-finalizers!)
  (check-equal? (probe-pool-used 0) used)
  (check-equal? (process-device-bytes) held)
  (native-model-release! m))
