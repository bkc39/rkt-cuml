#lang racket/base

(require (only-in cuml/ensemble
                  random-forest-classifier-fit
                  random-forest-classifier-predict
                  random-forest-classifier-predict-proba)
         (only-in racket/list make-list)
         (only-in raft device-matrix)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/process-memory.rkt" test-fit-memory)
         (only-in "private/random-forest-data.rkt" grid-problem problem-codes problem-features))

(define (setup)
  (define p (grid-problem 2000 3 8))
  (define labels (problem-codes p))
  (define X (on-matrix (map (lambda (row) (append row row)) (problem-features p)) 'float32))
  (define w (on-vector (make-list 2000 0.5) 'float32))
  (define negative (on-vector (cons -1.0 (make-list 1999 1.0)) 'float32))
  (define wrong-columns (device-matrix 5 7 #:dtype 'float32))
  (define (fit #:weights [weights w] #:max-features [max-features 'sqrt])
    (random-forest-classifier-fit X
                                  labels
                                  #:sample-weight weights
                                  #:max-features max-features
                                  #:n-estimators 10
                                  #:n-streams 2))
  (values
   (lambda ()
     (define r (fit))
     (random-forest-classifier-predict r X)
     (random-forest-classifier-predict-proba r X)
     (check-cuml-error 'logic
                       "random-forest-classifier-predict: X: expected 8 columns, got 7"
                       (lambda () (random-forest-classifier-predict r wrong-columns))))
   (list (list "random-forest-classifier-fit: sample-weight: element 0: expected at least 0, got -1"
               (lambda () (fit #:weights negative)))
         (list (string-append "random-forest-classifier-fit: max-features: expected a whole "
                              "number from 1 to the 8 columns of X, got 9")
               (lambda () (fit #:max-features 9))))))

(define fit-and-apply-buffers 5)

(define encoded-codes 1)

(test-fit-memory "random forest"
                 #:rounds 20
                 #:sample-every 10
                 #:setup setup
                 #:buffers-per-round fit-and-apply-buffers
                 #:buffers-per-refusal encoded-codes)
