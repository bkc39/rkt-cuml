#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/deposit deposit-for/who)
         (only-in cuml/core/private/hyperparameters bound-params define-hyperparameters)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in racket/match match-define struct*)
         (only-in raft current-device-resources device-vector? dtype)
         (only-in raft/unsafe deposit->list)
         (only-in "apply.rkt"
                  checked-columns/who
                  columns-of
                  decision-values/who
                  fit-settings/who
                  float-matrix/who
                  svm-kernel-fit)
         (only-in "kernel.rkt" svm-kernel svm-solver)
         (only-in "native.rkt" cuml-svm-svr-fit-job))

(provide (struct-out svr-result)
         svr-fit
         svr-fit/who
         svr-params
         svr-predict
         svr-predict/who)

(struct svr-result
        (support-vectors support
                         dual-coef
                         intercept
                         n-support
                         n-iter
                         kernel
                         degree
                         gamma
                         coef0
                         cache-size
                         n-features-in))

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

(define/who (y-targets who X y)
  (unless (device-vector? y)
    (logic-error "~a: y: expected a device-vector, got ~e" who y))
  (unless (eq? (dtype y) (dtype X))
    (logic-error "~a: y: expected dtype ~a (X's), got ~a" who (dtype X) (dtype y))))

(define/who (svr-fit who
                     X
                     y
                     #:sample-weight [sample-weight #f]
                     #:hyperparameters svr-params
                     #:resources [resources (current-device-resources)])
  (float-matrix/who who X)
  (y-targets/who who X y)
  (define-values (kernel-settings solver-settings w)
    (fit-settings/who who X y (bound-params svr-params) sample-weight))
  (match-define (svm-kernel code degree₀ mode gamma₀ coef0₀ cache) kernel-settings)
  (match-define (svm-solver C₀ tol₀ epsilon₀ max-iter₀ nochange) solver-settings)
  (define out (deposit-for/who who resources))
  (define-values (resolved n-iter n-support)
    (cuml-svm-svr-fit-job who
                          resources
                          X
                          y
                          w
                          out
                          code
                          degree₀
                          mode
                          gamma₀
                          coef0₀
                          C₀
                          tol₀
                          epsilon₀
                          cache
                          max-iter₀
                          nochange))
  (match-define (list support-vectors support dual intercept) (deposit->list out))
  (svr-result support-vectors
              support
              dual
              intercept
              n-support
              n-iter
              kernel
              degree₀
              resolved
              coef0₀
              cache
              (columns-of X)))

(define/who (svr-predict who result X #:resources [resources (current-device-resources)])
  (unless (svr-result? result)
    (logic-error "~a: result: expected an svr-result, got ~e" who result))
  (match-define (struct* svr-result
                         ([support-vectors sv] [dual-coef dual]
                                               [intercept intercept]
                                               [kernel kernel]
                                               [degree degree]
                                               [gamma gamma]
                                               [coef0 coef0]
                                               [cache-size cache]))
    result)
  (checked-columns/who who sv X)
  (decision-values/who who
                       (svm-kernel-fit sv dual intercept kernel degree gamma coef0 cache)
                       X
                       resources))
