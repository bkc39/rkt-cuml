#lang racket/base

(require (only-in racket/dict in-dict)
         (only-in racket/list make-list rest)
         (only-in racket/match match match-define)
         (only-in "common-data.rkt" columns-of)
         (only-in "random-forest-referee.rkt" exact-log visit-left visit-rows))

(provide (struct-out bounded)
         (struct-out side)
         make-training
         side-of
         split-gain
         threshold-gains)

;; The rows of a fit in exact rationals: a vector for each column, the targets
;; and the weights.
(struct training (columns targets weights))

(define (exact-vector xs)
  (list->vector (map inexact->exact xs)))

(define (make-training features targets weights)
  (training (map list->vector (columns-of features))
            (exact-vector targets)
            (exact-vector (or weights (make-list (length targets) 1)))))

;; The weight of some rows and the sum of their weighted targets.
(struct side (weight total))

;; A value, and how far rounding may move what cuML has for it.
(struct bounded (value error))

(define (side-of t rows)
  (match-define (training _ targets weights) t)
  (for/fold ([weight 0]
             [total 0]
             #:result (side weight total))
            ([i (in-list rows)])
    (define w (vector-ref weights i))
    (values (+ weight w) (+ total (* w (vector-ref targets i))))))

;; What a node's gains are bounded by: all of its rows, their weighted mean
;; |target| and the largest.
(struct node (all magnitude largest))

(define (node-of t v)
  (match-define (training _ targets weights) t)
  (define rows (visit-rows v))
  (define all (side-of t rows))
  (define sizes
    (for/list ([i (in-list rows)])
      (abs (vector-ref targets i))))
  (define magnitudes
    (for/sum ([i (in-list rows)] [size (in-list sizes)]) (* size (vector-ref weights i))))
  (node all (/ magnitudes (side-weight all)) (apply max sizes)))

(define (mean-of s)
  (/ (side-total s) (side-weight s)))

(define (rest-of all left)
  (side (- (side-weight all) (side-weight left)) (- (side-total all) (side-total left))))

;; What the kernels of objectives.cuh gain by a split, over the node's weight,
;; and twice how far they round it: u is the unit roundoff of X's dtype, and sums
;; how far a sum of the targets is off, relative to that of their sizes.
(define (gain criterion u sums at left)
  (match-define (node all magnitude largest) at)
  (define right (rest-of all left))
  (define weight (side-weight all))
  (define mean (mean-of all))
  (define (shared f
            )
    (/ (+ (f left) (f right)) weight))
  (define (logs)
    (for/list ([s (in-list (list all left right))])
      (abs (exact-log (mean-of s)))))
  (define (times-log s)
    (* (side-total s) (exact-log (mean-of s))))
  (define (weighed-log s)
    (* (side-weight s) (exact-log (mean-of s))))
  (define least (min mean (mean-of left) (mean-of right)))
  (match criterion
    ['mse
     (bounded (- (shared (lambda
                          [s]
                          [*
                           (side-total s)
                           (mean-of s)])
                   )
                 (* mean mean))
              (* (+ (* 22 u) (* 8 sums)) largest magnitude))]
    ['poisson
     (bounded (- (shared times-log
                   )
                 (* mean (exact-log mean)))
              (* (+ (* 18 u) (* 4 sums)) magnitude (add1 (apply max (logs)))))]
    ['gamma
     (bounded (- (exact-log mean)
                 (shared weighed-log
                   ))
              (+ (* 18 u (add1 (apply max (logs)))) (/ (* 4 sums magnitude) least)))]
    ['inverse-gaussian
     (define halves
       (shared (lambda
                [s]
                [/
                 (side-weight s)
                 (* 2 (mean-of s))])
         ))
     (bounded (- halves (/ (* 2 mean)))
              (+ (* 16 u halves) (/ (* 4 sums magnitude) (* least least))))]))

(define (split-gain criterion t v #:unit u #:sums [sums 0])
  (gain criterion u sums (node-of t v) (side-of t (visit-left v))))

;; objectives.cuh splits off no side of these whose targets add up to 10 epsilon.
(define (takes-side? criterion u s)
  (or (eq? criterion 'mse) (> (side-total s) (* 20 u))))

;; The rows at or below each value of a column but its largest, as a side and
;; their number.
(define (left-sides column t rows)
  (define (value i)
    (vector-ref column i))
  (match-define (training _ targets weights) t)
  (define sorted (sort rows < #:key value))
  (for/fold ([weight 0]
             [total 0]
             [sides '()]
             #:result sides)
            ([i (in-list sorted)]
             [next (in-list (rest sorted))]
             [count (in-naturals 1)])
    (define w (vector-ref weights i))
    (define heavier (+ weight w))
    (define larger (+ total (* w (vector-ref targets i))))
    (values heavier
            larger
            (if (= (value i) (value next))
                sides
                (cons (cons (side heavier larger) count) sides)))))

;; The gain of each threshold of each column that leaves least rows on either
;; side.
(define (threshold-gains criterion t v #:unit u #:sums [sums 0] #:least [least 1])
  (define at (node-of t v))
  (define rows (visit-rows v))
  (define most (- (length rows) least))
  (for*/list ([column (in-list (training-columns t))]
              [(left count) (in-dict (left-sides column t rows))]
              #:when (<= least count most)
              #:when (takes-side? criterion u left)
              #:when (takes-side? criterion u (rest-of (node-all at) left)))
    (gain criterion u sums at left)))
