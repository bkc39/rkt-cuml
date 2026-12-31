#lang racket/base

(require (only-in racket/list split-at)
         (only-in racket/match match-define)
         (only-in "private/common-data.rkt" seeded)
         (only-in "private/neighbors-data.rkt" kind-rows)
         (only-in "private/neighbors-twin-data.rkt" check-sklearn-radius-twins radius-twin)
         (only-in "private/python-env.rkt" test-twin))

(define configs '((uniform 0.1) (grid 1.4142135623730951) (dyadic 0.5)))

(test-twin "scikit-learn's radius graph differs from ours only at the band's pairs"
  (check-sklearn-radius-twins (for*/list ([d (in-list '(1 2 3))]
                                          [config (in-list configs)]
                                          [query? (in-list '(#t #f))])
                                (match-define (list kind radius) config)
                                (define-values (X Q)
                                  (seeded (+ 70 d) (lambda () (split-at (kind-rows kind 440 d) 400))))
                                (radius-twin (format "~a d ~a ~a" config d (if query? "query" "self"))
                                             X
                                             (and query? Q)
                                             radius
                                             'brute))))
