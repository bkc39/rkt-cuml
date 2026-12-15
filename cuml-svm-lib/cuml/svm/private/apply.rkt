#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/deposit deposit-for/who)
         (only-in cuml/core/private/hyperparameters define-codes)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in racket/match match-define)
         (only-in raft device-matrix? dtype shape)
         (only-in raft/unsafe deposit->list)
         (only-in "kernel.rkt" kernel-code)
         (only-in "native.rkt" cuml-svm-apply-job))

(provide (struct-out svm-kernel-fit)
         checked-columns/who
         decision-values/who
         float-matrix/who)

(struct svm-kernel-fit (support-vectors dual-coef intercept kernel degree gamma coef0 cache-size))

(define float-dtypes '(float32 float64))

(define/who (float-matrix who X #:dtype [dt #f])
  (define allowed
    (if dt
        (list dt)
        float-dtypes))
  (define wanted (or dt "float32 or float64"))
  (if (and (device-matrix? X) (memq (dtype X) allowed))
      X
      (logic-error "~a: X: expected a device-matrix of ~a, got ~e" who wanted X)))

(define/who (checked-columns who sv X)
  (match-define (list _ columns) (shape sv))
  (float-matrix/who who X #:dtype (dtype sv))
  (match-define (list _ given) (shape X))
  (unless (= given columns)
    (logic-error "~a: X: expected ~a columns, got ~a" who columns given)))

(define-codes apply-mode [decision 0] [labels 1])

(define/who (decision-values who fit X resources #:classes [classes #f] #:mode [mode 'decision])
  (match-define (svm-kernel-fit sv dual intercept kernel degree gamma coef0 cache) fit)
  (define out (deposit-for/who who resources))
  (cuml-svm-apply-job who
                      resources
                      X
                      sv
                      dual
                      intercept
                      classes
                      out
                      (kernel-code kernel)
                      degree
                      gamma
                      coef0
                      cache
                      (apply-mode mode))
  (match-define (list v) (deposit->list out))
  v)
