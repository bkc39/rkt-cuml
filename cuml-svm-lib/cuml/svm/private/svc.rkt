#lang racket/base

(require (only-in cuml/core exn:fail:cuml exn:fail:cuml?)
         (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/deposit deposit-for/who)
         (only-in cuml/core/private/hyperparameters bound-params define-hyperparameters)
         (only-in cuml/core/private/labels
                  class-codes/who
                  class-view
                  decode-labels
                  device-kind
                  list-kind?
                  y-kind/who)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in racket/list make-list)
         (only-in racket/match match match-define struct*)
         (only-in raft
                  current-device-resources
                  device-matrix
                  device-vector->flvector
                  dtype
                  exn:fail:raft-kind
                  list*->device-matrix
                  list->device-vector)
         (only-in "apply.rkt"
                  checked-columns/who
                  columns-of
                  decision-values/who
                  fit-regions
                  fit-settings/who
                  float-matrix/who
                  result->kernel-fit)
         (only-in "kernel.rkt" precomputed? svm-kernel svm-solver)
         (only-in "multiclass.rkt"
                  binary-problem
                  binary-problems
                  class-multipliers/who
                  class-weight-value/who
                  first-maxima
                  flvector->list
                  ovo-scores
                  ovr-rows
                  shape-value/who
                  svc-multiclass-result
                  svc-multiclass-result-decision-function-shape
                  svc-multiclass-result-estimators
                  svc-multiclass-result?)
         (only-in "native.rkt" cuml-svm-svc-fit-job svm-label-jobs)
         (only-in "svc-result.rkt"
                  struct:svc-result
                  svc-result
                  svc-result-cache-size
                  svc-result-classes
                  svc-result-coef0
                  svc-result-degree
                  svc-result-dual-coef
                  svc-result-gamma
                  svc-result-intercept
                  svc-result-kernel
                  svc-result-label-kind
                  svc-result-n-features-in
                  svc-result-n-iter
                  svc-result-n-support
                  svc-result-support
                  svc-result-support-vectors
                  svc-result?))

(provide (struct-out svc-result)
         svc-decision-function
         svc-decision-function/who
         svc-fit
         svc-fit/who
         svc-params
         svc-predict
         svc-predict/who)

(define-hyperparameters svc-params
  [kernel 'rbf]
  [degree 3]
  [gamma 'scale]
  [coef0 0.0]
  [C 1.0]
  [tol 1e-3]
  [cache-size 1024.0]
  [max-iter #f]
  [nochange-steps 1000]
  [decision-function-shape 'ovo]
  [class-weight #f])

(define ((two-or-more who) classes)
  (match classes
    [(list only) (logic-error "~a: y: expected at least two classes, got one (~e)" who only)]
    [_ (void)]))

(define (empty-class who label)
  (logic-error "~a: sample-weight: class ~e has no row of positive weight" who label))

(define (empty-label classes problem code)
  (match-define (binary-problem _ _ positive) problem)
  (match code
    [-1 #f]
    [-2 (list-ref classes (if (zero? positive) 1 0))]
    [c (list-ref classes c)]))

(define (suffixed e suffix)
  (raise (exn:fail:cuml (string-append (exn-message e) suffix)
                        (exn-continuation-marks e)
                        (exn:fail:raft-kind e))))

(define (problem-suffix classes problem)
  (match problem
    [(binary-problem 2 _ _) #f]
    [(binary-problem _ -1 positive)
     (format "; fitting class ~e against the rest" (list-ref classes positive))]
    [(binary-problem _ negative positive)
     (format "; fitting class ~e against class ~e"
             (list-ref classes negative)
             (list-ref classes positive))]))

(define (binary-fit who X codes w cw-view problem classes kind settings resources)
  (match-define (list (svm-kernel code degree₀ mode gamma₀ coef0₀ cache)
                      (svm-solver C₀ tol₀ _ max-iter₀ nochange)
                      kernel)
    settings)
  (match-define (binary-problem k negative positive) problem)
  (define out (deposit-for/who who resources))
  (define suffix (problem-suffix classes problem))
  (define-values (resolved n-iter negatives positives empty)
    (with-handlers ([(lambda (e) (and suffix (exn:fail:cuml? e))) (lambda (e) (suffixed e suffix))])
      (cuml-svm-svc-fit-job who
                            resources
                            X
                            codes
                            w
                            cw-view
                            out
                            k
                            negative
                            positive
                            code
                            degree₀
                            mode
                            gamma₀
                            coef0₀
                            C₀
                            tol₀
                            cache
                            max-iter₀
                            nochange)))
  (define empty-one (empty-label classes problem empty))
  (when empty-one
    (empty-class who empty-one))
  (match-define (list support-vectors support dual intercept) (fit-regions out kernel))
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
              (and (not (precomputed? kernel)) resolved)
              coef0₀
              cache
              (columns-of X)))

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
  (define shape (shape-value/who who decision-function-shape))
  (define cw (class-weight-value/who who class-weight))
  (define-values (classes codes)
    (class-codes/who who svm-label-jobs kind y (two-or-more who) resources))
  (define k (length classes))
  (define multipliers (class-multipliers/who who kind classes codes cw (dtype X)))
  (define cw-view
    (and multipliers (list->device-vector multipliers #:dtype 'float64 #:resources resources)))
  (define settings (list kernel-settings solver-settings kernel))
  (define (fit problem labels label-kind)
    (binary-fit who X codes w cw-view problem labels label-kind settings resources))
  (cond
    [(= k 2) (fit (binary-problem 2 0 1) classes kind)]
    [else
     (define binary-kind (y-kind/who who '(0 1)))
     (svc-multiclass-result
      (for/list ([problem (in-list (binary-problems k shape))])
        (struct-copy svc-result (fit problem classes kind) [classes '(0 1)] [label-kind binary-kind]))
      classes
      kind
      shape
      (or multipliers (make-list k 1.0))
      (columns-of X))]))

(define (result-refusal who result)
  (logic-error "~a: result: expected an svc-result or svc-multiclass-result, got ~e" who result))

(define (applied who result X mode resources)
  (match-define (struct* svc-result ([classes classes] [label-kind kind])) result)
  (define fit (result->kernel-fit svc-result result))
  (checked-columns/who who fit X)
  (decision-values/who who
                       fit
                       X
                       resources
                       #:classes (and (eq? mode 'labels) (class-view kind classes resources))
                       #:mode mode))

(define (estimator-decisions who result X resources)
  (define fits
    (map (lambda (e) (result->kernel-fit svc-result e)) (svc-multiclass-result-estimators result)))
  (for ([fit (in-list fits)])
    (checked-columns/who who fit X))
  (map (lambda (fit) (device-vector->flvector (decision-values/who who fit X resources))) fits))

(define (multiclass-rows who result X resources)
  (match-define (struct* svc-multiclass-result ([classes classes] [decision-function-shape shape]))
    result)
  (define decisions (estimator-decisions who result X resources))
  (match shape
    ['ovo (ovo-scores decisions (length classes))]
    ['ovr (ovr-rows decisions)]))

(define (multiclass-dtype result X)
  (match (svc-multiclass-result-decision-function-shape result)
    ['ovo 'float64]
    ['ovr (dtype X)]))

(define/who (svc-decision-function who result X #:resources [resources (current-device-resources)])
  (match result
    [(? svc-result?) (applied who result X 'decision resources)]
    [(struct* svc-multiclass-result ([classes classes]))
     (define dt (multiclass-dtype result X))
     (match (multiclass-rows who result X resources)
       ['() (device-matrix 0 (length classes) #:dtype dt #:resources resources)]
       [rows (list*->device-matrix (map flvector->list rows) #:dtype dt #:resources resources)])]
    [_ (result-refusal who result)]))

(define/who (svc-predict who result X #:resources [resources (current-device-resources)])
  (match result
    [(struct* svc-result ([classes classes] [label-kind (? list-kind?)]))
     (decode-labels classes (applied who result X 'labels resources))]
    [(? svc-result?) (applied who result X 'labels resources)]
    [(struct* svc-multiclass-result ([classes classes] [label-kind kind]))
     (define table (list->vector classes))
     (define labels
       (for/list ([c (in-list (first-maxima (multiclass-rows who result X resources)))])
         (vector-ref table c)))
     (match kind
       [(device-kind dt) (list->device-vector labels #:dtype dt #:resources resources)]
       [_ labels])]
    [_ (result-refusal who result)]))
