#lang racket/base

(require (only-in cuml/ensemble random-forest-regressor-fit)
         (only-in "common-data.rkt" on-vector)
         (only-in "random-forest-refusals.rkt" check-fit-refusals fit-changed rows)
         (only-in "random-forest-regression-data.rkt"
                  fit-regression
                  grid-regression
                  regression-targets))

(provide check-refusals
         fit-of
         small-fit
         targets)

(define problem (grid-regression rows 1))
(define targets (regression-targets problem))

(define (fit-of changes)
  (fit-changed random-forest-regressor-fit targets changes #:target on-vector))

(define (small-fit)
  (fit-regression problem 'float32 (hasheq 'n-estimators 3 'n-streams 1)))

(define (check-refusals table)
  (check-fit-refusals 'random-forest-regressor-fit fit-of small-fit table))
