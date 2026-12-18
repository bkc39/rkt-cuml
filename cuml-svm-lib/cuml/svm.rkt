#lang racket/base

(require "svm/private/svc.rkt"
         "svm/private/svr.rkt")

(provide (except-out (all-from-out "svm/private/svc.rkt")
                     svc-decision-function/who
                     svc-fit/who
                     svc-predict/who)
         (except-out (all-from-out "svm/private/svr.rkt") svr-fit/who svr-predict/who))
