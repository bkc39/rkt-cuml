#lang racket/base

(require (only-in racket/list drop-right first index-where)
         (only-in racket/match match-define struct*)
         (only-in rackunit check-equal? check-false check-true test-case)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/svm-data.rkt"
                  case-fit
                  kkt-cases
                  result->svm-fit
                  svm-case
                  svm-fit
                  svr-kkt-cases
                  weighted-cases)
         (only-in "private/svm-oracle.rkt"
                  kkt-box-excess
                  kkt-duals-nonnegative
                  kkt-of
                  kkt-rows-exact
                  kkt-support-exact
                  kkt-zero-weight-alpha))

(define (exactness c fit)
  (define k (kkt-of c fit))
  (list (kkt-support-exact k) (kkt-rows-exact k)))

(define (fitted c)
  (result->svm-fit (case-fit c)))

(test-gpu "K6 and K7 refuse a repeated or missing support index and a support vector off X's rows"
  (define c (first (kkt-cases)))
  (define fit (fitted c))
  (match-define (struct* svm-fit
                         ([sv (cons (cons v row) rows)] [support (and support (list* i _ more))]))
    fit)
  (test-case "the fit as returned"
    (check-equal? (exactness c fit) '(#t #t)))
  (test-case "a repeated index"
    (check-equal? (exactness c (struct-copy svm-fit fit [support (list* i i more)])) '(#f #f)))
  (test-case "a truncated support"
    (check-equal? (exactness c (struct-copy svm-fit fit [support (drop-right support 1)])) '(#f #f)))
  (test-case "a support vector off its row"
    (check-equal? (exactness c (struct-copy svm-fit fit [sv (cons (cons (+ v 1/64) row) rows)]))
                  '(#t #f))))

(test-gpu "K1 refuses a negated svc dual, its box an svr dual past -C, and K5 a dual of a zero-weight row"
  (test-case "a negated svc support dual"
    (define c (first (kkt-cases)))
    (define fit (fitted c))
    (match-define (struct* svm-fit ([dual (cons d more)])) fit)
    (check-true (kkt-duals-nonnegative (kkt-of c fit)))
    (check-false (kkt-duals-nonnegative (kkt-of c (struct-copy svm-fit fit [dual (cons (- d) more)])))))
  (test-case "an svr dual of -1.5·C"
    (define c (first (svr-kkt-cases)))
    (define fit (fitted c))
    (match-define (struct* svm-case ([C C])) c)
    (match-define (struct* svm-fit ([dual (cons _ more)])) fit)
    (check-true (<= (kkt-box-excess (kkt-of c fit)) 1))
    (check-true (> (kkt-box-excess (kkt-of c (struct-copy svm-fit fit [dual (cons (* -3/2 C) more)])))
                   1)))
  (test-case "a nonzero dual on a zero-weight row"
    (define c (first (weighted-cases)))
    (define fit (fitted c))
    (match-define (struct* svm-case ([w w])) c)
    (match-define (struct* svm-fit ([support support] [dual dual])) fit)
    (define i (index-where w zero?))
    (check-equal? (kkt-zero-weight-alpha (kkt-of c fit)) 0)
    (check-true (positive? (kkt-zero-weight-alpha
                            (kkt-of c
                                    (struct-copy svm-fit
                                                 fit
                                                 [support (append support (list i))]
                                                 [dual (append dual '(1/2))])))))))
