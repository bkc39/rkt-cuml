#lang racket/base

(require (for-syntax syntax/parse/pre)
         (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/deposit deposit-for/who)
         (only-in cuml/core/private/hyperparameters define-codes)
         (only-in cuml/core/private/labels weight-view/who y-rows/who)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in racket/match match match-define struct*)
         (only-in raft device-matrix? dtype shape)
         (only-in raft/unsafe deposit->list)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "kernel.rkt" kernel-code precomputed? svm-settings/who)
         (only-in "native.rkt" cuml-svm-apply-job))

(provide checked-columns/who
         columns-of
         decision-values/who
         fit-regions
         fit-settings/who
         float-matrix/who
         result->kernel-fit)

(struct svm-kernel-fit
        (support-vectors support
                         dual-coef
                         intercept
                         n-features-in
                         kernel
                         degree
                         gamma
                         coef0
                         cache-size))

(define-syntax-parse-rule (result->kernel-fit result-struct:id result:expr)
  (match result
    [(struct* result-struct
              ([support-vectors sv] [support support]
                                    [dual-coef dual]
                                    [intercept intercept]
                                    [n-features-in d]
                                    [kernel kernel]
                                    [degree degree]
                                    [gamma gamma]
                                    [coef0 coef0]
                                    [cache-size cache]))
     (svm-kernel-fit sv support dual intercept d kernel degree gamma coef0 cache)]))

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

(define (fit-regions out kernel)
  (define regions (deposit->list out))
  (if (precomputed? kernel)
      (cons #f regions)
      regions))

(define (columns-of X)
  (match-define (list _ columns) (shape X))
  columns)

(define/who (fit-settings who X y params sample-weight)
  (define-values (kernel-settings solver-settings) (svm-settings/who who params (dtype X)))
  (define w (weight-view/who who sample-weight))
  (match-define (list rows columns) (shape X))
  (when (zero? rows)
    (logic-error "~a: X: expected at least 1 row, got 0" who))
  (when (and (precomputed? (hash-ref params 'kernel)) (not (= rows columns)))
    (logic-error "~a: X: expected a square kernel matrix, got ~ax~a" who rows columns))
  (y-rows/who who rows y)
  (values kernel-settings solver-settings w))

(define/who (checked-columns who fit X)
  (match-define (struct* svm-kernel-fit
                         ([dual-coef dual] [n-features-in columns] [kernel kernel] [gamma gamma]))
    fit)
  (float-matrix/who who X #:dtype (dtype dual))
  (unless (exact-positive-integer? columns)
    (logic-error "~a: n-features-in: expected an exact positive integer, got ~e" who columns))
  (unless (or (precomputed? kernel) (flonum? gamma))
    (logic-error "~a: gamma: expected a flonum for kernel ~a, got ~e" who kernel gamma))
  (define given (columns-of X))
  (unless (= given columns)
    (logic-error "~a: X: expected ~a columns, got ~a" who columns given)))

(define-codes apply-mode [decision 0] [labels 1])

(define/who (decision-values who fit X resources #:classes [classes #f] #:mode [mode 'decision])
  (match-define (struct* svm-kernel-fit
                         ([support-vectors sv] [support support]
                                               [dual-coef dual]
                                               [intercept intercept]
                                               [kernel kernel]
                                               [degree degree]
                                               [gamma gamma]
                                               [coef0 coef0]
                                               [cache-size cache]))
    fit)
  (define out (deposit-for/who who resources))
  (cuml-svm-apply-job who
                      resources
                      X
                      sv
                      (and (precomputed? kernel) support)
                      dual
                      intercept
                      classes
                      out
                      (kernel-code kernel)
                      degree
                      (if (precomputed? kernel) 0.0 gamma)
                      coef0
                      cache
                      (apply-mode mode))
  (match-define (list v) (deposit->list out))
  v)
