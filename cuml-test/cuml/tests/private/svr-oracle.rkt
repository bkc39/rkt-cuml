#lang racket/base

(require (only-in threading ~>)
         (only-in "svm-data.rkt" svr-kkt-cases svr-weighted-cases)
         (only-in "svm-oracle.rkt" cases-of check-cases check-kkt narrow stepped))

(provide check-svr-law
         check-svr-weighted-kkt
         half-span
         initial-gap
         span-epsilon)

(define (check-svr-law dt epsilon)
  (check-cases (cases-of (svr-kkt-cases) #:dtypes (list dt) #:epsilon epsilon) check-kkt))

(define (check-svr-weighted-kkt dt)
  (check-cases (cases-of (svr-weighted-cases) #:dtypes (list dt)) check-kkt))

(define (half-span ys [tol 0])
  (/ (- (apply max ys) (apply min ys) tol) 2))

(define (initial-gap dt ys ε)
  (define e (narrow dt ε))
  (define low (narrow dt (- (- e) (apply min ys))))
  (~> (- e (apply max ys)) (narrow dt _) (- low _) (narrow dt _)))

(define (span-epsilon dt ys tol k)
  (~> (half-span ys (narrow dt tol)) (narrow dt _) (stepped dt _ k)))
