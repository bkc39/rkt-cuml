#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/deposit deposit-for/who)
         (only-in cuml/core/private/hyperparameters
                  boolean->int
                  bound-params
                  define-codes
                  define-hyperparameters)
         (only-in cuml/core/private/label-codes prop:label-codes)
         (only-in cuml/core/private/labels
                  class-codes/who
                  class-view
                  class-weight-value/who
                  class-weights/who
                  classes-of-kind?
                  decode-labels
                  increasing-classes?
                  label-codes/who
                  label-kind?
                  list-kind?
                  weight-view/who
                  y-kind/who
                  y-rows/who)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in racket/list rest split-at-right)
         (only-in racket/match match match-define struct*)
         (only-in raft current-device-resources device-matrix? dtype list->device-vector shape)
         (only-in raft/unsafe deposit->list)
         (only-in "forest.rkt"
                  forest-model-n-outputs
                  forest-model-of/who
                  forest-model?
                  forest-query/who)
         (only-in "native.rkt"
                  cuml-ensemble-forest-classify-job
                  cuml-ensemble-random-forest-classifier-fit-job
                  ensemble-label-jobs)
         (only-in "random-forest.rkt"
                  checked-importances/who
                  checked-oob/who
                  feature-shape/who
                  forest-arguments/who
                  oob-fields
                  oob-flag/who))

(provide (struct-out random-forest-classifier-result)
         random-forest-classifier-fit
         random-forest-classifier-fit/who
         random-forest-classifier-params
         random-forest-classifier-predict
         random-forest-classifier-predict-log-proba
         random-forest-classifier-predict-log-proba/who
         random-forest-classifier-predict-proba
         random-forest-classifier-predict-proba/who
         random-forest-classifier-predict/who)

(struct random-forest-classifier-result
        (forest classes label-kind feature-importances oob-score oob-decision-function)
  #:guard
  (lambda (forest classes kind importances score proba name)
    (cond
      [(not (forest-model? forest))
       (logic-error "~a: forest: expected a forest-model, got ~e" name forest)]
      [(not (label-kind? kind))
       (logic-error "~a: label-kind: expected the label kind of a fitted result, got ~e" name kind)]
      [(not (classes-of-kind? kind classes))
       (logic-error "~a: classes: expected a list of labels of the result's label kind, got ~e"
                    name
                    classes)]
      [(not (= (length classes) (forest-model-n-outputs forest)))
       (logic-error "~a: classes: expected ~a, one for each output of the forest, got ~a"
                    name
                    (forest-model-n-outputs forest)
                    (length classes))]
      [(not (increasing-classes? kind classes))
       (logic-error "~a: classes: expected distinct labels in increasing order, got ~e" name classes)]
      [else
       (define n-classes (length classes))
       (define-values (oob-score oob-decision-function)
         (checked-oob/who name
                          score
                          'oob-decision-function
                          proba
                          (and (device-matrix? proba)
                               (eq? (dtype proba) 'float64)
                               (equal? (rest (shape proba)) (list n-classes)))
                          (format "a device-matrix of float64, ~a columns wide" n-classes)))
       (values forest
               classes
               kind
               (checked-importances/who name forest importances)
               oob-score
               oob-decision-function)]))
  #:property prop:label-codes
  (lambda (who result y resources)
    (match-define (struct* random-forest-classifier-result ([classes classes] [label-kind kind]))
      result)
    (label-codes/who who ensemble-label-jobs classes kind y resources)))

(define-hyperparameters random-forest-classifier-params
  [n-estimators 100]
  [split-criterion 'gini]
  [max-depth #f]
  [max-leaf-nodes #f]
  [max-features 'sqrt]
  [n-bins 128]
  [min-samples-leaf 1]
  [min-samples-split 2]
  [min-impurity-decrease 0.0]
  [bootstrap #t]
  [max-samples 1.0]
  [oob-score #f]
  [class-weight #f]
  [random-state 0]
  [n-streams 4]
  [max-batch-size 4096])

(define-codes criterion-code [gini 0] [entropy 1])
(define-codes classify-mode [labels 0] [proba 1] [log-proba 2])

(define (criterion-value who criterion)
  (match (criterion-code criterion)
    [-1 (logic-error "~a: split-criterion: expected 'gini or 'entropy, got ~e" who criterion)]
    [code code]))

(define/who (random-forest-classifier-fit who
                                          X
                                          y
                                          #:sample-weight [sample-weight #f]
                                          #:hyperparameters random-forest-classifier-params
                                          #:resources [resources (current-device-resources)])
  (match-define (list rows columns) (feature-shape/who who X))
  (define kind (y-kind/who who y))
  (define criterion (criterion-value who split-criterion))
  (define params (bound-params random-forest-classifier-params))
  (define arguments (forest-arguments/who who params rows columns))
  (define oob (oob-flag/who who params))
  (define cw (class-weight-value/who who class-weight))
  (define w (weight-view/who who sample-weight))
  (y-rows/who who rows y)
  (define-values (classes codes) (class-codes/who who ensemble-label-jobs kind y resources))
  (define weights
    (and (hash? cw)
         (list->device-vector (class-weights/who who kind classes cw)
                              #:dtype 'float64
                              #:resources resources)))
  (define model-out (deposit-for/who who resources))
  (define importances-out (deposit-for/who who resources))
  (define oob-out (deposit-for/who who resources))
  (define (fit)
    (apply cuml-ensemble-random-forest-classifier-fit-job
           who
           resources
           X
           codes
           w
           weights
           model-out
           importances-out
           oob-out
           oob
           (length classes)
           (boolean->int (eq? cw 'balanced))
           criterion
           arguments))
  (define-values (facts others) (split-at-right (call-with-values fit list) 2))
  (match-define (list weightless score) others)
  (unless (= weightless -1)
    (logic-error "~a: y: class ~e has no weight" who (list-ref classes weightless)))
  (define forest (forest-model-of/who who model-out (lambda () (apply values facts))))
  (match-define (list importances) (deposit->list importances-out))
  (apply random-forest-classifier-result
         forest
         classes
         kind
         importances
         (oob-fields oob score oob-out)))

(define (classified who result X mode resources)
  (unless (random-forest-classifier-result? result)
    (logic-error "~a: result: expected a random-forest-classifier-result, got ~e" who result))
  (match-define (struct* random-forest-classifier-result
                         ([forest forest] [classes classes] [label-kind kind]))
    result)
  (define anchor (forest-query/who who forest X))
  (define labels (and (eq? mode 'labels) (class-view kind classes resources)))
  (define out (deposit-for/who who resources))
  (cuml-ensemble-forest-classify-job who resources anchor X labels (classify-mode mode) out)
  (match-define (list answers) (deposit->list out))
  answers)

(define/who (random-forest-classifier-predict who
                                              result
                                              X
                                              #:resources [resources (current-device-resources)])
  (define labels (classified who result X 'labels resources))
  (match result
    [(struct* random-forest-classifier-result ([classes classes] [label-kind (? list-kind?)]))
     (decode-labels classes labels)]
    [_ labels]))

(define/who (random-forest-classifier-predict-proba who
                                                    result
                                                    X
                                                    #:resources
                                                    [resources (current-device-resources)])
  (classified who result X 'proba resources))

(define/who (random-forest-classifier-predict-log-proba who
                                                        result
                                                        X
                                                        #:resources
                                                        [resources (current-device-resources)])
  (classified who result X 'log-proba resources))
