#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/deposit deposit-for/who)
         (only-in cuml/core/private/hyperparameters bound-params define-codes define-hyperparameters)
         (only-in cuml/core/private/labels weight-view/who y-targets/who)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in racket/match match-define)
         (only-in raft current-device-resources device-vector? dtype)
         (only-in raft/unsafe deposit->list)
         (only-in "forest.rkt"
                  forest-model-n-outputs
                  forest-model-of/who
                  forest-model?
                  forest-query/who)
         (only-in "native.rkt"
                  cuml-ensemble-forest-regress-job
                  cuml-ensemble-random-forest-regressor-fit-job)
         (only-in "random-forest.rkt" checked-importances/who feature-shape/who forest-arguments/who))

(provide (struct-out random-forest-regressor-result)
         random-forest-regressor-fit
         random-forest-regressor-fit/who
         random-forest-regressor-params
         random-forest-regressor-predict
         random-forest-regressor-predict/who)

(struct random-forest-regressor-result (forest feature-importances oob-score oob-prediction)
  #:guard
  (lambda (forest importances score prediction name)
    (cond
      [(not (and (forest-model? forest) (= (forest-model-n-outputs forest) 1)))
       (logic-error "~a: forest: expected a forest-model of one output, got ~e" name forest)]
      [(not (or (not score) (flonum? score)))
       (logic-error "~a: oob-score: expected a flonum or #f, got ~e" name score)]
      [(and score (not (and (device-vector? prediction) (eq? (dtype prediction) 'float64))))
       (logic-error "~a: oob-prediction: expected a device-vector of float64, got ~e"
                    name
                    prediction)]
      [(and prediction (not score))
       (logic-error "~a: oob-prediction: expected #f without an oob-score, got ~e" name prediction)]
      [else (values forest (checked-importances/who name forest importances) score prediction)])))

(define-hyperparameters random-forest-regressor-params
  [n-estimators 100]
  [split-criterion 'mse]
  [max-depth #f]
  [max-leaf-nodes #f]
  [max-features 1.0]
  [n-bins 128]
  [min-samples-leaf 1]
  [min-samples-split 2]
  [min-impurity-decrease 0.0]
  [bootstrap #t]
  [max-samples 1.0]
  [random-state 0]
  [n-streams 4]
  [max-batch-size 4096])

(define-codes criterion-code [mse 2] [poisson 3] [gamma 4] [inverse-gaussian 5])

(define (criterion-value who criterion)
  (if (memq criterion '(mse poisson gamma inverse-gaussian))
      (criterion-code criterion)
      (logic-error "~a: split-criterion: expected 'mse, 'poisson, 'gamma or 'inverse-gaussian, got ~e"
                   who
                   criterion)))

(define/who (random-forest-regressor-fit who
                                         X
                                         y
                                         #:sample-weight [sample-weight #f]
                                         #:hyperparameters random-forest-regressor-params
                                         #:resources [resources (current-device-resources)])
  (match-define (list rows columns) (feature-shape/who who X))
  (define criterion (criterion-value who split-criterion))
  (define arguments
    (forest-arguments/who who (bound-params random-forest-regressor-params) rows columns))
  (y-targets/who who X y)
  (define w (weight-view/who who sample-weight))
  (define model-out (deposit-for/who who resources))
  (define importances-out (deposit-for/who who resources))
  (define (fit)
    (apply cuml-ensemble-random-forest-regressor-fit-job
           who
           resources
           X
           y
           w
           model-out
           importances-out
           criterion
           arguments))
  (define forest (forest-model-of/who who model-out fit))
  (match-define (list importances) (deposit->list importances-out))
  (random-forest-regressor-result forest importances #f #f))

(define/who (random-forest-regressor-predict who
                                             result
                                             X
                                             #:resources [resources (current-device-resources)])
  (unless (random-forest-regressor-result? result)
    (logic-error "~a: result: expected a random-forest-regressor-result, got ~e" who result))
  (define anchor (forest-query/who who (random-forest-regressor-result-forest result) X))
  (define out (deposit-for/who who resources))
  (cuml-ensemble-forest-regress-job who resources anchor X out)
  (match-define (list answers) (deposit->list out))
  answers)
