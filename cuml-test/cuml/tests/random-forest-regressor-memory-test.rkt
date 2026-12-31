#lang racket/base

(require (only-in cuml/ensemble random-forest-regressor-fit random-forest-regressor-predict)
         (only-in racket/list list-set make-list)
         (only-in racket/match match-define)
         (only-in raft device-matrix)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/process-memory.rkt" test-fit-memory)
         (only-in "private/random-forest-regression-data.rkt" grid-regression regression))

(define rows 2000)

(define (setup)
  (match-define (regression features targets) (grid-regression rows 8))
  (define X (on-matrix features 'float32))
  (define y (on-vector targets 'float32))
  (define w (on-vector (make-list rows 0.5) 'float32))
  (define negative (on-vector (cons -1.0 (make-list (sub1 rows) 1.0)) 'float32))
  (define zeros (on-vector (make-list rows 0.0) 'float32))
  (define with-zero (on-vector (list-set targets 0 0.0) 'float32))
  (define wrong-columns (device-matrix 5 7 #:dtype 'float32))
  (define (fit #:targets [ys y] #:weights [weights w] #:split-criterion [criterion 'mse])
    (random-forest-regressor-fit X
                                 ys
                                 #:sample-weight weights
                                 #:split-criterion criterion
                                 #:n-estimators 10
                                 #:n-streams 2))
  (values
   (lambda ()
     (random-forest-regressor-predict (fit) X)
     (random-forest-regressor-predict (fit #:split-criterion 'gamma) X)
     (check-cuml-error 'logic
                       "random-forest-regressor-predict: X: expected 4 columns, got 7"
                       (lambda ()
                         (random-forest-regressor-predict (fit #:targets zeros) wrong-columns))))
   (list (list "random-forest-regressor-fit: sample-weight: element 0: expected at least 0, got -1"
               (lambda () (fit #:weights negative)))
         (list "random-forest-regressor-fit: y: 'gamma needs targets above 0, got 0 at row 0"
               (lambda () (fit #:targets with-zero #:split-criterion 'gamma))))))

(define fits 3)
(define buffers-of-a-fit 2)
(define predictions 2)

(test-fit-memory "random forest regression"
                 #:rounds 20
                 #:sample-every 10
                 #:setup setup
                 #:buffers-per-round (+ (* fits buffers-of-a-fit) predictions))
