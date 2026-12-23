#lang racket/base

(require (only-in racket/flonum ->fl fl* fl/)
         (only-in racket/list first)
         (only-in racket/match match-define)
         (only-in rackunit
                  check-equal?
                  check-pred
                  check-regexp-match
                  current-check-handler
                  exn:test:check?
                  test-case)
         (only-in "private/cuml-error.rkt" raised)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/python-env.rkt" floats->bits)
         (only-in "private/svm-oracle.rkt" check-cases test-gpu-part)
         (only-in "private/svm-twin-data.rkt" one-rounding?))

(define d 4)

(define variance 1.25)

(define gamma (fl/ 1.0 (fl* (->fl d) variance)))

(define steps '((-3 #f) (-2 #f) (-1 #t) (0 #t) (1 #t) (2 #f) (3 #f)))

(test-case "a variance within one ulp of Python's is accepted in each dtype, and none further"
  (for* ([dt (in-list dtypes)]
         [step (in-list steps)])
    (define bits (first (floats->bits dt (list variance))))
    (match-define (list k accepted) step)
    (check-equal? (one-rounding? dt d gamma (hasheq 'variance_bits (list (+ bits k))))
                  accepted
                  (format "~a ~a ulp" dt k))))

(define-namespace-anchor anchor)

(define (expanded form)
  (parameterize ([current-namespace (namespace-anchor->namespace anchor)])
    (expand form)))

(test-case "a part past its count is refused at expansion"
  (define e (raised (lambda () (expanded '(test-gpu-part "t" #:part 3 #:of 2 (void))))))
  (check-pred exn:fail:syntax? e)
  (check-regexp-match #rx"expected #:part at most #:of" (exn-message e)))

(test-case "a selection with no case fails"
  (define e
    (parameterize ([current-check-handler raise])
      (with-handlers ([exn:test:check? values])
        (check-cases '() void)
        #f)))
  (check-pred exn:test:check? e))
