#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/hyperparameters define-hyperparameters)
         (only-in raft current-device-resources))

(provide (struct-out svr-result)
         svr-fit
         svr-fit/who
         svr-params
         svr-predict
         svr-predict/who)

(struct svr-result
        (support-vectors support dual-coef intercept n-support n-iter kernel degree gamma coef0 cache-size))

(define-hyperparameters svr-params
  [kernel 'rbf]
  [degree 3]
  [gamma 'scale]
  [coef0 0.0]
  [C 1.0]
  [tol 1e-3]
  [epsilon 0.1]
  [cache-size 1024.0]
  [max-iter #f]
  [nochange-steps 1000])

(define/who (svr-fit who
                     X
                     y
                     #:sample-weight [sample-weight #f]
                     #:hyperparameters svr-params
                     #:resources [resources (current-device-resources)])
  (error 'unimplemented))

(define/who (svr-predict who result X #:resources [resources (current-device-resources)])
  (error 'unimplemented))
