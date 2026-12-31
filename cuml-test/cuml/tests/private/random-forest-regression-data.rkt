#lang racket/base

(require (only-in cuml/ensemble random-forest-regressor-fit)
         (only-in racket/list shuffle take)
         (only-in racket/match match-define)
         (only-in racket/math exact-floor)
         (only-in raft list*->device-matrix)
         (only-in "common-data.rkt" on-vector seeded)
         (only-in "estimator-data.rkt" apply-options)
         (only-in "random-forest-data.rkt" grid-problem problem-features))

(provide (struct-out regression)
         criteria
         distinct-regression
         fit-regression
         grid-regression
         real-regression
         regression-rows)

(struct regression (features targets) #:transparent)

(define criteria '(mse poisson gamma inverse-gaussian))

(define (regression-rows p)
  (length (regression-targets p)))

(define (exponential)
  (- (log (- 1.0 (random)))))

(define (target row)
  (match-define (list* a b c _) row)
  (+ a (* 1/2 b c) (exponential) (exponential) 0.1))

;; Positive targets that no sum holds exactly.
(define (real-regression n seed)
  (define features (problem-features (grid-problem n 2 seed)))
  (regression features (seeded seed (lambda () (map target features)))))

(define (sixty-fourths v)
  (/ (add1 (exact-floor (* 64 v))) 64.0))

;; Targets on a grid of 1/64, so that their sums are exact in either dtype.
(define (grid-regression n seed)
  (define p (real-regression n seed))
  (struct-copy regression p [targets (map sixty-fourths (regression-targets p))]))

(define most-distinct 256)

;; Distinct whole targets of at most 256, and a last column in their order.
(define (distinct-regression n seed)
  (define targets
    (seeded seed
            (lambda ()
              (take (shuffle (for/list ([i (in-range most-distinct)])
                               (add1 i)))
                    n))))
  (regression (for/list ([row (in-list (problem-features (grid-problem n 2 seed)))]
                         [y (in-list targets)])
                (append row (list (/ y 8.0))))
              targets))

(define (fit-regression p
                        dtype
                        [options (hasheq)]
                        #:weights [weights #f]
                        #:layout [layout 'row-major])
  (match-define (regression features targets) p)
  (apply-options random-forest-regressor-fit
                 (hash-set options 'sample-weight (on-vector weights dtype))
                 (list*->device-matrix features #:dtype dtype #:layout layout)
                 (on-vector targets dtype)))
