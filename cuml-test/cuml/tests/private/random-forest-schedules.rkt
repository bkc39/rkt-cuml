#lang racket/base

(require (only-in racket/match match-define)
         (only-in rackunit check-equal?)
         (only-in raft device-resources with-device-resources)
         (only-in "random-forest-data.rkt" check-one-forest dyadic-weights grown-of real-weights))

(provide check-schedules
         check-threads
         weightings)

(define schedules
  '((1 1 row-major) (1 4096 col-major) (2 7 row-major) (4 100 col-major) (4 4096 row-major)))

;; fit takes streams, a batch size and the layout of X.
(define (check-schedules fit)
  (check-one-forest (for/list ([schedule (in-list schedules)])
                      (match-define (list streams batch layout) schedule)
                      (grown-of (fit (hasheq 'n-streams streams 'max-batch-size batch) layout)))))

;; Weights of so many rows, each with whether to bootstrap them.
(define (weightings rows)
  (list (list #f #t)
        (list #f #f)
        (list (real-weights rows) #t)
        (list (dyadic-weights rows 5 #:zeros? #t) #f)))

;; Each fit takes the resources to fit on.
(define (check-threads fits)
  (define (alone fit)
    (with-device-resources ([r (device-resources)])
      (grown-of (fit r))))
  (define in-turn (map alone fits))
  (for ([_ (in-range 3)])
    (define got (make-vector (length fits) #f))
    (define threads
      (for/list ([fit (in-list fits)]
                 [i (in-naturals)])
        (thread (lambda () (vector-set! got i (alone fit))))))
    (for-each thread-wait threads)
    (check-equal? (vector->list got) in-turn)))
