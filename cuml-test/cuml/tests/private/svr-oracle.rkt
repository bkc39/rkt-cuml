#lang racket/base

(require (only-in "svm-data.rkt" svr-kkt-cases svr-weighted-cases)
         (only-in "svm-oracle.rkt" cases-of check-cases check-kkt narrow stepped))

(provide check-svr-law
         check-svr-weighted-kkt
         initial-gap
         span-epsilon)

(define (check-svr-law dt epsilon)
  (check-cases (cases-of (svr-kkt-cases) #:dtypes (list dt) #:epsilon epsilon) check-kkt))

(define (check-svr-weighted-kkt dt)
  (check-cases (cases-of (svr-weighted-cases) #:dtypes (list dt)) check-kkt))

(define (initial-gap dt ys ε)
  (define e (narrow dt ε))
  (narrow dt (- (narrow dt (- (- e) (apply min ys))) (narrow dt (- e (apply max ys))))))

(define (span-epsilon dt ys tol k)
  (stepped dt (narrow dt (/ (- (apply max ys) (apply min ys) (narrow dt tol)) 2)) k))
