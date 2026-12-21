#lang racket/base

(require (only-in cuml/core/private/label-codes prop:label-codes)
         (only-in cuml/core/private/labels classes-of-kind? label-codes/who label-kind?)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in racket/match match-define struct*)
         (only-in "native.rkt" svm-label-jobs))

(provide (struct-out svc-result))

(struct svc-result
        (support-vectors support
                         dual-coef
                         intercept
                         n-support
                         classes
                         label-kind
                         n-iter
                         kernel
                         degree
                         gamma
                         coef0
                         cache-size
                         n-features-in)
  #:guard
  (lambda (sv s dual b n-support classes kind n-iter kernel degree gamma coef0 cache-size d name)
    (cond
      [(not (label-kind? kind))
       (logic-error "~a: label-kind: expected the label kind of a fitted result, got ~e" name kind)]
      [(not (classes-of-kind? kind classes))
       (logic-error "~a: classes: expected a list of labels of the result's label kind, got ~e"
                    name
                    classes)]
      [else
       (values sv s dual b n-support classes kind n-iter kernel degree gamma coef0 cache-size d)]))
  #:property prop:label-codes
  (lambda (who result y resources)
    (match-define (struct* svc-result ([classes classes] [label-kind kind])) result)
    (label-codes/who who svm-label-jobs classes kind y resources)))
