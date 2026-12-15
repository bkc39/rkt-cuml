#lang racket/base

(require (only-in rackunit check-equal? check-true test-case)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svm-data.rkt" dyadic-regression)
         (only-in "private/svm-oracle.rkt" narrow)
         (only-in "private/svm-twin-data.rkt" fixture trial twin-answers twin-request)
         (only-in "private/svr-oracle.rkt" initial-gap span-epsilon)
         (only-in "private/svr-twin-data.rkt" svr-twin))

(define z-tol 1e-3)

(define (refused-epsilons dt ys)
  (for*/list ([k (in-range -4 5)]
              [ε (in-value (span-epsilon dt ys z-tol k))]
              #:when (< (initial-gap dt (apply min ys) (apply max ys) ε) (narrow dt z-tol)))
    ε))

(test-twin "Python cuML finds no support vector for any fit svr-fit refuses as having none"
  (for* ([dt (in-list dtypes)]
         [seed (in-list '(1 2))])
    (define-values (X y) (dyadic-regression 60 3 seed))
    (define ys
      (for/list ([v (in-list y)])
        (narrow dt v)))
    (define t (trial (fixture (format "regression seed ~a" seed) X ys) dt 'rbf 1.0))
    (define epsilons (refused-epsilons dt ys))
    (test-case (format "~a seed ~a" dt seed)
      (check-true (pair? epsilons))
      (for ([ε (in-list epsilons)]
            [theirs (in-list (twin-answers svr-twin
                                           (for/list ([ε (in-list epsilons)])
                                             (twin-request svr-twin
                                                           "cuml-fit"
                                                           t
                                                           1.0
                                                           #:settings
                                                           (hasheq 'epsilon ε 'tol z-tol)))))])
        (check-equal? (hash-ref theirs 'support) '() (format "Z epsilon ~a" ε))))))
