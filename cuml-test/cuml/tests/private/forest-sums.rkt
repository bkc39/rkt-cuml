#lang racket/base

(require (only-in racket/match match-define)
         (only-in rackunit check-equal? check-true)
         (only-in "common-data.rkt" gamma unit-roundoff)
         (only-in "forest-answers.rkt" forest-dtype)
         (only-in "forest-predict-referee.rkt"
                  referee-average-factor
                  referee-output-leaves
                  referee-sums
                  referee-transform)
         (only-in "forest-referee.rkt" host-forest))

(provide check-rows=
         check-values
         exact-sums?
         no-slack)

;; For each row, how far rounding may move the largest of its sums.
(define (rounding f X)
  (match-define (host-forest (hash-table ['n-trees n-trees] ['base-scores base-scores]) _) f)
  (define factor (referee-average-factor f))
  (define relative (gamma (+ n-trees 3) (unit-of f)))
  (for/list ([row (in-list (referee-output-leaves f X))])
    (define magnitudes
      (for/list ([leaves (in-list row)]
                 [base (in-list base-scores)])
        (+ (/ (apply + (map abs leaves)) factor) (abs (inexact->exact base)))))
    (* relative (apply max magnitudes))))

(define (unit-of f)
  (inexact->exact (unit-roundoff (forest-dtype f))))

(define (exact-sums? f)
  (define factor (referee-average-factor f))
  (= factor (expt 2 (sub1 (integer-length (truncate factor))))))

(define (identity? f)
  (match-define (host-forest header _) f)
  (equal? (hash-ref header 'postprocessor) "identity"))

(define (check-values f X got #:slacks [slacks (rounding f X)])
  (define ulps
    (if (identity? f)
        0
        (* 16 (unit-of f))))
  (define wanted (referee-sums f X))
  (check-equal? (map length got) (map length wanted))
  (for ([row (in-list got)]
        [sums (in-list wanted)]
        [slack (in-list slacks)]
        [i (in-naturals)])
    (define least (referee-transform f sums (- slack)))
    (define most (referee-transform f sums slack))
    (check-true (for/and ([v (in-list row)]
                          [low (in-list least)]
                          [high (in-list most)])
                  (<= (* (- 1 ulps) (inexact->exact low))
                      (inexact->exact v)
                      (* (+ 1 ulps) (inexact->exact high))))
                (format "row ~a: got ~e, expected ~e to ~e" i row least most))))

(define (no-slack X)
  (for/list ([_ (in-list X)])
    0))

(define (check-rows= got want)
  (check-equal? (map length got) (map length want))
  (check-true (for/and ([g (in-list got)]
                        [w (in-list want)])
                (andmap = g w))
              (format "got ~e, expected ~e" got want)))
