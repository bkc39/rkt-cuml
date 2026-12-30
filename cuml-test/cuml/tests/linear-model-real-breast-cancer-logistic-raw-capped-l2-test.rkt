#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/raw-breast-cancer.rkt" raw-breast-cancer)
         (only-in "private/real-logistic-data.rkt" check-raw-rescued))

(define float64-l2-4000-cap 9e-4)

(define capped
  `((float32 (l2 0.01 #f) 1000 either #f) (float64 (l2 0.01 #f) 4000 accepted ,float64-l2-4000-cap)
                                          (float32 (l2 0.01 #f) 4000 either #f)))

(test-gpu "raw l2 at C 0.01: within float64's cap or float32's residual bound, or refused"
  (check-raw-rescued raw-breast-cancer capped '()))
