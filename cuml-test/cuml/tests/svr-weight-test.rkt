#lang racket/base

(require (only-in cuml/svm svr-predict svr-result-gamma)
         (only-in racket/list append-map make-list)
         (only-in racket/match match-define struct*)
         (only-in rackunit check-equal? test-case)
         (only-in raft device-vector->list)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" worst)
         (only-in "private/linear-data.rkt" check-law-case dtypes law-case on-matrix)
         (only-in "private/svm-data.rkt"
                  case-fit
                  dyadic-regression
                  fresh-rows
                  result->svm-fit
                  svm-case
                  svm-fit))

(define-values (rows targets) (dyadic-regression 300 4 1))
(define probe (fresh-rows 200 4 1))

(define (regression-case name
                         dt
                         kernel
                         #:X [X rows]
                         #:y [y targets]
                         #:w [w #f]
                         #:gamma [gamma 'scale])
  (svm-case name X y w 1 kernel dt gamma 1/10))

(define (base-gamma dt)
  (svr-result-gamma (case-fit (regression-case "base" dt 'rbf))))

(define (predictions c)
  (match-define (struct* svm-case ([dtype dt])) c)
  (device-vector->list (svr-predict (case-fit c) (on-matrix probe dt))))

(define arms
  (for*/list ([dt (in-list dtypes)]
              [kernel (in-list '(linear poly rbf))])
    (list dt kernel)))

(define dropped
  (for/list ([i (in-range 300)])
    (zero? (modulo i 5))))

(define (kept xs)
  (for/list ([x (in-list xs)]
             [drop? (in-list dropped)]
             #:unless drop?)
    x))

(define kept-index
  (for/vector ([i (in-range 300)]
               [drop? (in-list dropped)]
               #:unless drop?)
    i))

(test-gpu "zero-weight rows fit as deleted rows"
  (define w
    (for/list ([drop? (in-list dropped)])
      (if drop? 0 1)))
  (for ([arm (in-list arms)])
    (match-define (list dt kernel) arm)
    (test-case (format "~a ~a" dt kernel)
      (define g (base-gamma dt))
      (define zeroed (regression-case "zeroed" dt kernel #:w w #:gamma g))
      (define deleted
        (regression-case "deleted" dt kernel #:X (kept rows) #:y (kept targets) #:gamma g))
      (match-define (struct* svm-fit ([support zs])) (result->svm-fit (case-fit zeroed)))
      (match-define (struct* svm-fit ([support ds])) (result->svm-fit (case-fit deleted)))
      (law-case "W2 support"
        (check-equal? zs
                      (for/list ([i (in-list ds)])
                        (vector-ref kept-index i))))
      (check-law-case "W2" (worst (predictions zeroed) (predictions deleted)) 0.0022))))

(test-gpu "integer weights fit as repeated rows"
  (define counts
    (for/list ([i (in-range 300)])
      (add1 (modulo (* 7 i) 3))))
  (define (repeated xs)
    (append-map (lambda (x k) (make-list k x)) xs counts))
  (for ([arm (in-list arms)])
    (match-define (list dt kernel) arm)
    (test-case (format "~a ~a" dt kernel)
      (define g (base-gamma dt))
      (define weighted (predictions (regression-case "weighted" dt kernel #:w counts #:gamma g)))
      (define repeat
        (predictions
         (regression-case "repeated" dt kernel #:X (repeated rows) #:y (repeated targets) #:gamma g)))
      (check-law-case "W3" (worst weighted repeat) 0.0076))))

(test-gpu "all weights 1 is bit-identical to no weights"
  (for ([arm (in-list arms)])
    (match-define (list dt kernel) arm)
    (test-case (format "~a ~a" dt kernel)
      (law-case "W4"
        (check-equal?
         (result->svm-fit (case-fit (regression-case "ones" dt kernel #:w (make-list 300 1))))
         (result->svm-fit (case-fit (regression-case "none" dt kernel))))))))
