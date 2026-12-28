#lang racket/base

(require (only-in cuml native-model-release! native-model-released? native-model? with-native-models)
         (only-in cuml/ensemble
                  bytes->forest-model
                  forest-model->bytes
                  forest-model-dtype
                  forest-model-n-features
                  forest-model-n-outputs
                  forest-model-n-trees
                  forest-model?)
         (only-in racket/match match match-define)
         (only-in rackunit check-equal? check-false check-true test-case)
         (only-in raft device-resources with-device-resources)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/forest-data.rkt" random-host-forest small-forest)
         (only-in "private/forest-referee.rkt"
                  bytes->host-forest
                  host-forest
                  host-forest->bytes
                  repeated-forest-bytes
                  with-header)
         (only-in "private/program.rkt" run-program))

(define seeds (in-range 32))

(define version-bytes 12)

(define (round-trip bytes)
  (with-native-models ([m (bytes->forest-model bytes)]) (forest-model->bytes m)))

(test-case "the referee's reader inverts its writer"
  (for ([seed seeds])
    (define bytes (host-forest->bytes (random-host-forest seed)))
    (check-equal? (host-forest->bytes (bytes->host-forest bytes)) bytes)))

(test-gpu "a loaded forest gives back the bytes it was loaded from"
  (for ([seed seeds])
    (test-case (format "seed ~a" seed)
      (define bytes (host-forest->bytes (random-host-forest seed)))
      (check-equal? (round-trip bytes) bytes))))

(test-gpu "bytes of Treelite 4.0 to 4.7 come back changed only in their version"
  (define newest (host-forest->bytes (small-forest)))
  (for ([minor (in-range 8)])
    (define older (host-forest->bytes (with-header (small-forest) 'minor minor 'patch 0)))
    (check-equal? (subbytes older version-bytes) (subbytes newest version-bytes))
    (check-equal? (round-trip older) newest)))

(test-gpu "bytes that cross in several pieces come back whole"
  (define many (repeated-forest-bytes (small-forest) (quotient (* 9 1024 1024) 500)))
  (check-true (> (bytes-length many) (* 8 1024 1024)))
  (check-true (equal? (round-trip many) many)))

(test-gpu "a model's dtype and sizes are its bytes' and outlive its release"
  (for ([seed seeds])
    (define f (random-host-forest seed))
    (match-define (host-forest header _) f)
    (define m (bytes->forest-model (host-forest->bytes f)))
    (define (sizes)
      (list (forest-model-dtype m)
            (forest-model-n-trees m)
            (forest-model-n-features m)
            (forest-model-n-outputs m)))
    (define expected
      (list (match (hash-ref header 'threshold-type)
              [2 'float32]
              [3 'float64])
            (hash-ref header 'n-trees)
            (hash-ref header 'n-features)
            (max (hash-ref header 'n-targets) (apply max (hash-ref header 'num-class)))))
    (check-equal? (sizes) expected)
    (native-model-release! m)
    (check-equal? (sizes) expected)))

(test-gpu "a forest-model is a native model that prints its dtype and trees"
  (define m (bytes->forest-model (host-forest->bytes (small-forest 'float64))))
  (check-true (forest-model? m))
  (check-true (native-model? m))
  (check-false (forest-model? "forest"))
  (check-equal? (format "~a" m) "#<forest-model float64 3 trees>")
  (with-native-models ([held m]) (check-false (native-model-released? held)))
  (check-true (native-model-released? m))
  (check-equal? (format "~a" m) "#<forest-model float64 3 trees released>"))

;; A dump shares the model's lock and takes host_guard_ alone, because Treelite's
;; serializer writes into the model. This test would pass without host_guard_:
;; every dump writes the same values.
(test-gpu "threads on their own resources read one model's bytes at once"
  (define bytes (host-forest->bytes (random-host-forest 5)))
  (define m (bytes->forest-model bytes))
  (define answers (make-channel))
  (for ([_ (in-range 4)])
    (thread (lambda ()
              (with-device-resources ([r (device-resources)])
                (channel-put answers
                             (for/and ([_ (in-range 10)])
                               (equal? (forest-model->bytes m #:resources r) bytes)))))))
  (check-equal? (for/list ([_ (in-range 4)])
                  (channel-get answers))
                '(#t #t #t #t)))

(test-gpu "hostile bytes never end the process that loads them"
  (match-define (list status output errors)
    (run-program `(module hostile racket/base
                    (require (only-in cuml exn:fail:cuml?)
                             (only-in cuml/ensemble bytes->forest-model))
                    (define whole ,(host-forest->bytes (random-host-forest 2)))
                    (define n (bytes-length whole))
                    (random-seed 197)
                    (define (refused? bytes)
                      (with-handlers ([exn:fail:cuml? (lambda (_) #t)])
                        (bytes->forest-model bytes)
                        #f))
                    (define cuts
                      (for/and ([_ (in-range 200)])
                        (refused? (subbytes whole 0 (random n)))))
                    (for ([_ (in-range 600)])
                      (define bytes (bytes-copy whole))
                      (bytes-set! bytes (random n) (random 256))
                      (refused? bytes))
                    (for ([_ (in-range 200)])
                      (define bytes (bytes-copy whole))
                      (define at (random (- n 8)))
                      (bytes-copy! bytes at (make-bytes 8 (random 256)))
                      (refused? bytes))
                    (write cuts))))
  (check-equal? (list status output) '(0 "#t") errors))
