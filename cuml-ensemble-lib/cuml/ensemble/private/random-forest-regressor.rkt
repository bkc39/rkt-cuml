#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/deposit deposit-for/who)
         (only-in cuml/core/private/hyperparameters bound-params define-codes define-hyperparameters)
         (only-in cuml/core/private/labels weight-view/who y-targets/who)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in racket/list split-at-right)
         (only-in racket/match match match-define)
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
         (only-in "random-forest.rkt"
                  checked-importances/who
                  checked-oob/who
                  feature-shape/who
                  forest-arguments/who
                  oob-fields
                  oob-flag/who))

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
      [else
       (define-values (oob-score oob-prediction)
         (checked-oob/who name
                          score
                          'oob-prediction
                          prediction
                          (and (device-vector? prediction) (eq? (dtype prediction) 'float64))
                          "a device-vector of float64"))
       (values forest (checked-importances/who name forest importances) oob-score oob-prediction)])))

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
  [oob-score #f]
  [random-state 0]
  [n-streams 4]
  [max-batch-size 4096])

(define-codes criterion-code [mse 2] [poisson 3] [gamma 4] [inverse-gaussian 5])

(define (criterion-value who criterion)
  (match (criterion-code criterion)
    [-1
     (logic-error "~a: split-criterion: expected 'mse, 'poisson, 'gamma or 'inverse-gaussian, got ~e"
                  who
                  criterion)]
    [code code]))

(define/who (random-forest-regressor-fit who
                                         X
                                         y
                                         #:sample-weight [sample-weight #f]
                                         #:hyperparameters random-forest-regressor-params
                                         #:resources [resources (current-device-resources)])
  (match-define (list rows columns) (feature-shape/who who X))
  (define criterion (criterion-value who split-criterion))
  (define params (bound-params random-forest-regressor-params))
  (define arguments (forest-arguments/who who params rows columns))
  (define oob (oob-flag/who who params))
  (y-targets/who who X y)
  (define w (weight-view/who who sample-weight))
  (define model-out (deposit-for/who who resources))
  (define importances-out (deposit-for/who who resources))
  (define oob-out (deposit-for/who who resources))
  (define (fit)
    (apply cuml-ensemble-random-forest-regressor-fit-job
           who
           resources
           X
           y
           w
           model-out
           importances-out
           oob-out
           oob
           criterion
           arguments))
  (define-values (facts scores) (split-at-right (call-with-values fit list) 1))
  (match-define (list score) scores)
  (define forest (forest-model-of/who who model-out (lambda () (apply values facts))))
  (match-define (list importances) (deposit->list importances-out))
  (apply random-forest-regressor-result forest importances (oob-fields oob score oob-out)))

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
