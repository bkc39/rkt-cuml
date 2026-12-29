#lang racket/base

(require (only-in racket/match match)
         (only-in rackunit check-equal? test-case)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/random-forest-data.rkt"
                  check-one-forest
                  fit-problem
                  grown-of
                  wide-columns
                  wide-problem))

(define rows 200)

(test-gpu "a whole max-features is that many columns, and every column is #f"
  (define p (wide-problem rows))
  (define (grow m)
    (grown-of (fit-problem p 'float32 (hasheq 'n-streams 1 'n-estimators 2 'max-features m))))
  (for ([m (in-range 1 wide-columns)])
    (test-case (format "~a columns" m)
      (check-equal? (grow m) (grow (/ (+ m 1/2) wide-columns)))))
  (check-one-forest (list (grow wide-columns) (grow #f) (grow 1.0))))

(define (named-fraction name)
  (match name
    ['sqrt (/ (sqrt 22.0) 22.0)]
    ['log2 (/ (/ (log 22.0) (log 2.0)) 22.0)]))

(test-gpu "'sqrt and 'log2 are their fractions of the columns"
  (define p (wide-problem rows))
  (define (grow m)
    (grown-of (fit-problem p 'float32 (hasheq 'n-streams 1 'n-estimators 2 'max-features m))))
  (for ([name (in-list '(sqrt log2))])
    (check-equal? (grow name) (grow (named-fraction name)))))
