#lang racket/base

(require (only-in cuml/ensemble
                  random-forest-classifier-predict-proba
                  random-forest-classifier-result-feature-importances)
         (only-in racket/list append* make-list)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-false test-case)
         (only-in raft device-matrix->list* device-vector->list)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/forest-referee.rkt" host-forest)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/random-forest-data.rkt"
                  class-counts
                  dyadic-weights
                  fit-problem
                  grid-problem
                  grown-of
                  problem
                  problem-codes
                  problem-features
                  problem-n-classes
                  result->host-forest))

(define dtypes '(float32 float64))
(define rows 200)

(define (weight-of codes weights c)
  (for/sum ([w (in-list weights)] [code (in-list codes)] #:when (= c code)) (inexact->exact w)))

(test-gpu "class weights multiply the sample weights"
  (for* ([dt (in-list dtypes)]
         [bootstrap? (in-list '(#t #f))]
         [own (in-list (list #f (dyadic-weights rows 9)))])
    (test-case (format "~a, bootstrap ~a, sample weights ~a" dt bootstrap? (and own #t))
      (define p (grid-problem rows 3 6))
      (define codes (problem-codes p))
      (define options (hasheq 'n-streams 1 'n-estimators 5 'bootstrap bootstrap?))
      (define by-class (hash 0 0.5 1 2.0 2 4.0))
      (define products
        (for/list ([w (in-list (or own (make-list rows 1.0)))]
                   [c (in-list codes)])
          (* w (hash-ref by-class c))))
      (check-equal?
       (grown-of (fit-problem p dt (hash-set options 'class-weight by-class) #:weights own))
       (grown-of (fit-problem p dt options #:weights products))))))

(test-gpu "'balanced weighs a class by all the weight over the classes times its own"
  (for* ([dt (in-list dtypes)]
         [own (in-list (list #f (dyadic-weights rows 9)))])
    (test-case (format "~a, sample weights ~a" dt (and own #t))
      (define p (grid-problem rows 3 6))
      (define codes (problem-codes p))
      (define k (problem-n-classes p))
      (define weights (or own (make-list rows 1.0)))
      (define total (apply + (map inexact->exact weights)))
      (define balanced
        (for/hash ([c (in-range k)])
          (values c
                  (/ (exact->inexact total)
                     (* (exact->inexact k) (exact->inexact (weight-of codes weights c)))))))
      (define (grow class-weight)
        (grown-of (fit-problem p
                               dt
                               (hasheq 'n-streams 1 'n-estimators 5 'class-weight class-weight)
                               #:weights own)))
      (check-equal? (grow 'balanced) (grow balanced))
      (check-false (equal? (grow 'balanced) (grow #f))))))

;; ---------------------------------------------------------------------------
;; weights and repeated rows

(define (repeated p counts)
  (match-define (problem features codes k) p)
  (define (repeat xs)
    (append* (for/list ([x (in-list xs)]
                        [n (in-list counts)])
               (make-list n x))))
  (problem (repeat features) (repeat codes) k))

(define (without-counts r)
  (match-define (host-forest header trees) (result->host-forest r))
  (host-forest header
               (for/list ([tree (in-list trees)])
                 (hash-remove tree 'data-count))))

(define (weighted-and-repeated dt k seed)
  (define p (grid-problem 120 k seed))
  (define counts
    (for/list ([i (in-range 120)])
      (add1 (modulo (* 5 (+ i seed)) 7))))
  (define options (hasheq 'n-streams 1 'n-estimators 4 'bootstrap #f 'n-bins 1024 'max-depth 5))
  (values p
          (fit-problem p dt options #:weights (map exact->inexact counts))
          (fit-problem (repeated p counts) dt options)))

(test-gpu "without bootstrap a whole weight is as many copies of its row"
  (for* ([dt (in-list dtypes)]
         [k (in-list class-counts)]
         [seed (in-range 2)])
    (test-case (format "~a, ~a classes, seed ~a" dt k seed)
      (define-values (p weighted copied) (weighted-and-repeated dt k seed))
      (define X (on-matrix (problem-features p) dt))
      (check-equal? (without-counts weighted) (without-counts copied))
      (check-equal? (device-matrix->list* (random-forest-classifier-predict-proba weighted X))
                    (device-matrix->list* (random-forest-classifier-predict-proba copied X))))))

(test-gpu "the importances count rows, not weights"
  (define-values (_ weighted copied) (weighted-and-repeated 'float64 3 0))
  (define (importances r)
    (device-vector->list (random-forest-classifier-result-feature-importances r)))
  (check-false (equal? (importances weighted) (importances copied))))
