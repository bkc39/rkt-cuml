#lang racket/base

(require (only-in rackunit check-true test-case)
         (only-in "private/neighbors-oracle.rkt" ratio-of))

(define u (expt 2 -24))

(test-case "R1's euclidean bound covers a near-duplicate whose exact term is below its slack"
  (define s (expt 2 -40))
  (define ε 1)
  (define D (+ 1 u))
  (check-true (> (abs (- (* D D) s)) (+ ε (* 4 u s))))
  (check-true (<= (ratio-of 'euclidean D s ε) 1)))
