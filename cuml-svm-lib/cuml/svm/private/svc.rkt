#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/deposit deposit-for/who)
         (only-in cuml/core/private/hyperparameters bound-params define-hyperparameters)
         (only-in cuml/core/private/label-codes prop:label-codes)
         (only-in cuml/core/private/labels
                  class-codes/who
                  class-view
                  decode-labels
                  label-codes/who
                  label-kind?
                  list-kind?
                  y-kind/who)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in racket/match match match* match-define struct*)
         (only-in raft current-device-resources)
         (only-in "apply.rkt"
                  checked-columns/who
                  columns-of
                  decision-values/who
                  fit-regions
                  fit-settings/who
                  float-matrix/who
                  svm-kernel-fit)
         (only-in "kernel.rkt" svm-kernel svm-solver)
         (only-in "native.rkt" cuml-svm-svc-fit-job svm-label-jobs))

(provide (struct-out svc-result)
         svc-decision-function
         svc-decision-function/who
         svc-fit
         svc-fit/who
         svc-params
         svc-predict
         svc-predict/who)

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
    (if (label-kind? kind)
        (values sv s dual b n-support classes kind n-iter kernel degree gamma coef0 cache-size d)
        (logic-error "~a: label-kind: expected the label kind of a fitted result, got ~e" name kind)))
  #:property prop:label-codes
  (lambda (who result y resources)
    (match-define (struct* svc-result ([classes classes] [label-kind kind])) result)
    (label-codes/who who svm-label-jobs classes kind y resources)))

(define-hyperparameters svc-params
  [kernel 'rbf]
  [degree 3]
  [gamma 'scale]
  [coef0 0.0]
  [C 1.0]
  [tol 1e-3]
  [cache-size 1024.0]
  [max-iter #f]
  [nochange-steps 1000])

(define ((two-classes who) classes)
  (match classes
    [(list _ _) (void)]
    [(list only) (logic-error "~a: y: expected two classes, got one (~e)" who only)]
    [(list* a b _)
     (logic-error "~a: y: expected two classes, got ~a (~e ~e ...); multiclass svc is not supported"
                  who
                  (length classes)
                  a
                  b)]))

(define (empty-class who label)
  (logic-error "~a: sample-weight: class ~e has no row of positive weight" who label))

(define/who (svc-fit who
                     X
                     y
                     #:sample-weight [sample-weight #f]
                     #:hyperparameters svc-params
                     #:resources [resources (current-device-resources)])
  (float-matrix/who who X)
  (define kind (y-kind/who who y))
  (define-values (kernel-settings solver-settings w)
    (fit-settings/who who X y (bound-params svc-params) sample-weight))
  (match-define (svm-kernel code degree₀ mode gamma₀ coef0₀ cache) kernel-settings)
  (match-define (svm-solver C₀ tol₀ _ max-iter₀ nochange) solver-settings)
  (define-values (classes codes)
    (class-codes/who who svm-label-jobs kind y (two-classes who) resources))
  (define out (deposit-for/who who resources))
  (define-values (resolved n-iter negatives positives empty)
    (cuml-svm-svc-fit-job who
                          resources
                          X
                          codes
                          w
                          out
                          code
                          degree₀
                          mode
                          gamma₀
                          coef0₀
                          C₀
                          tol₀
                          cache
                          max-iter₀
                          nochange))
  (match* (empty classes)
    [(-1 _) (void)]
    [(0 (list negative _)) (empty-class who negative)]
    [(1 (list _ positive)) (empty-class who positive)])
  (match-define (list support-vectors support dual intercept) (fit-regions out code))
  (svc-result support-vectors
              support
              dual
              intercept
              (list negatives positives)
              classes
              kind
              n-iter
              kernel
              degree₀
              (and support-vectors resolved)
              coef0₀
              cache
              (columns-of X)))

(define (applied who result X mode resources)
  (unless (svc-result? result)
    (logic-error "~a: result: expected an svc-result, got ~e" who result))
  (match-define (struct* svc-result
                         ([support-vectors sv] [support support]
                                               [dual-coef dual]
                                               [intercept intercept]
                                               [classes classes]
                                               [label-kind kind]
                                               [kernel kernel]
                                               [degree degree]
                                               [gamma gamma]
                                               [coef0 coef0]
                                               [cache-size cache]
                                               [n-features-in d]))
    result)
  (define fit (svm-kernel-fit sv support dual intercept d kernel degree gamma coef0 cache))
  (checked-columns/who who fit X)
  (decision-values/who who
                       fit
                       X
                       resources
                       #:classes (and (eq? mode 'labels) (class-view kind classes resources))
                       #:mode mode))

(define/who (svc-decision-function who result X #:resources [resources (current-device-resources)])
  (applied who result X 'decision resources))

(define/who (svc-predict who result X #:resources [resources (current-device-resources)])
  (define labels (applied who result X 'labels resources))
  (match result
    [(struct* svc-result ([classes classes] [label-kind (? list-kind?)]))
     (decode-labels classes labels)]
    [_ labels]))
