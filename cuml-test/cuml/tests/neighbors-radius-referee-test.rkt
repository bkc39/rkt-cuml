#lang racket/base

(require (only-in racket/list split-at)
         (only-in racket/match match-define)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-data.rkt" kind-rows seeded)
         (only-in "private/neighbors-radius-oracle.rkt" check-radius-referee radius-searched))

(define configs
  '((uniform 0.1) (grid 1)
                  (grid 1.4142135623730951)
                  (grid 2)
                  (dyadic 0.25)
                  (dyadic 0.5)
                  (dyadic 1)
                  (duplicates 0.1)))

(define (rows-of kind d n)
  (seeded (+ (* 31 d) (length (memq kind '(uniform grid dyadic duplicates))))
          (lambda () (kind-rows kind n d))))

(define (check-config d config)
  (match-define (list kind radius) config)
  (define-values (X Q) (split-at (rows-of kind d 2200) 2000))
  (define X-self (rows-of kind d 1000))
  (for ([mode (in-list '(connectivity distance))])
    (check-radius-referee (format "~a d ~a r ~a ~a query" kind d radius mode)
                          (radius-searched X Q radius mode)
                          X
                          Q
                          radius
                          mode)
    (check-radius-referee (format "~a d ~a r ~a ~a self" kind d radius mode)
                          (radius-searched X-self #f radius mode)
                          X-self
                          #f
                          radius
                          mode)))

(test-gpu "the radius graph equals the float32 referee bitwise: indptr, ascending indices, data"
  (for* ([d (in-list '(1 2 3))]
         [config (in-list configs)])
    (check-config d config)))
