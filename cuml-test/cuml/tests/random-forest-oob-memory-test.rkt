#lang racket/base

(require (only-in cuml/ensemble
                  random-forest-classifier-fit
                  random-forest-classifier-predict
                  random-forest-regressor-fit
                  random-forest-regressor-predict)
         (only-in racket/match match-define)
         (only-in raft device-matrix list*->device-matrix)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/process-memory.rkt" test-fit-memory)
         (only-in "private/random-forest-data.rkt" grid-problem problem)
         (only-in "private/random-forest-regression-data.rkt" grid-regression regression-targets))

(define n 2000)

(define (setup)
  (match-define (problem features labels _) (grid-problem n 3 8))
  (define X (on-matrix features 'float32))
  (define columns (list*->device-matrix features #:dtype 'float32 #:layout 'col-major))
  (define y (on-vector (regression-targets (grid-regression n 8)) 'float32))
  (define one-row (device-matrix 1 4 #:dtype 'float32))
  (define one-target (on-vector '(1.0) 'float32))
  (define (fit rows targets)
    (random-forest-regressor-fit rows targets #:oob-score #t #:n-estimators 10 #:n-streams 2))
  (values
   (lambda ()
     (define r (random-forest-classifier-fit X labels #:oob-score #t #:n-estimators 10 #:n-streams 2))
     (random-forest-classifier-predict r X)
     (random-forest-regressor-predict (fit columns y) X))
   (list (list (string-append "random-forest-regressor-fit: oob-score: every tree drew every row; "
                              "raise #:n-estimators or lower #:max-samples")
               (lambda () (fit one-row one-target))))))

(define classifier-buffers 4)
(define regressor-buffers 3)
(define predictions 2)

(test-fit-memory "random forest with out-of-bag scores"
                 #:rounds 20
                 #:sample-every 10
                 #:setup setup
                 #:buffers-per-round (+ classifier-buffers regressor-buffers predictions))
