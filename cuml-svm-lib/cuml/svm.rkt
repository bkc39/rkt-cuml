#lang racket/base

(require (only-in "svm/private/multiclass.rkt"
                  struct:svc-multiclass-result
                  svc-multiclass-result
                  svc-multiclass-result-class-weight
                  svc-multiclass-result-classes
                  svc-multiclass-result-decision-function-shape
                  svc-multiclass-result-estimators
                  svc-multiclass-result-label-kind
                  svc-multiclass-result-n-features-in
                  svc-multiclass-result?)
         "svm/private/svc-result.rkt"
         "svm/private/svc.rkt"
         "svm/private/svr.rkt")

(provide (all-from-out "svm/private/multiclass.rkt")
         (all-from-out "svm/private/svc-result.rkt")
         (except-out (all-from-out "svm/private/svc.rkt")
                     svc-decision-function/who
                     svc-fit/who
                     svc-predict/who)
         (except-out (all-from-out "svm/private/svr.rkt") svr-fit/who svr-predict/who))
