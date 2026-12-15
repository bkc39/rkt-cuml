#lang racket/base

(require (only-in cuml/svm/private/svr svr-fit/who svr-params svr-predict/who)
         (only-in "estimator-support.rkt" define-predictor))

(provide svr
         svr-model
         svr?)

(define-predictor svr
  #:hyperparameters svr-params
  #:fit svr-fit/who
  #:predict svr-predict/who)
