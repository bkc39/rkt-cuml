#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/deposit deposit-for/who)
         (only-in cuml/core/private/hyperparameters define-codes)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in cuml/core/private/model
                  deposit->native-model/who
                  live-anchor/who
                  native-model
                  native-model-released?)
         (only-in racket/match match-define)
         (only-in raft current-device-resources device-matrix? dtype)
         (only-in raft/unsafe code->dtype deposit->list)
         (only-in "host-bytes.rkt"
                  host-bytes->bytes/who
                  host-bytes->uint64
                  host-bytes-fill!/who
                  with-host-bytes)
         (only-in "native.rkt"
                  cuml-ensemble-forest-dump-job
                  cuml-ensemble-forest-load-job
                  cuml-ensemble-forest-predict-job
                  cuml-ensemble-model-release-job))

(provide bytes->forest-model
         bytes->forest-model/who
         forest-model->bytes
         forest-model->bytes/who
         forest-model-dtype
         forest-model-leaf-ids
         forest-model-leaf-ids/who
         forest-model-n-features
         forest-model-n-outputs
         forest-model-n-trees
         forest-model-of/who
         forest-model-predict
         forest-model-predict-per-tree
         forest-model-predict-per-tree/who
         forest-model-predict/who
         forest-model?
         forest-query/who)

(struct forest-model native-model (dtype n-trees n-features n-outputs)
  #:property prop:custom-write
  (lambda (m port _mode)
    (define n (forest-model-n-trees m))
    (fprintf port
             "#<forest-model ~a ~a ~a~a>"
             (forest-model-dtype m)
             n
             (if (= n 1) "tree" "trees")
             (if (native-model-released? m) " released" ""))))

;; facts are what a load or a fit returns beside the model in out.
(define/who (forest-model-of who out facts)
  (match-define (list dtype-code _task n-trees n-features n-outputs _leaf-size opaque-bytes) facts)
  (define dtype (code->dtype dtype-code))
  (define (make kind anchor release state phantom size)
    (forest-model kind anchor release state phantom size dtype n-trees n-features n-outputs))
  (define-values (model _regions)
    (deposit->native-model/who who
                               'forest
                               out
                               cuml-ensemble-model-release-job
                               #:opaque-bytes opaque-bytes
                               #:make make))
  model)

(define/who (bytes->forest-model who bytes #:resources [resources (current-device-resources)])
  (unless (bytes? bytes)
    (logic-error "~a: bytes: expected a byte string, got ~e" who bytes))
  (define out (deposit-for/who who resources))
  (define facts
    (call-with-values
     (lambda ()
       (with-host-bytes #:who who ([held (bytes-length bytes)])
         (host-bytes-fill!/who who held bytes)
         (cuml-ensemble-forest-load-job who resources (host-bytes->uint64 held) out)))
     list))
  (forest-model-of/who who out facts))

(define/who (forest-anchor who model)
  (unless (forest-model? model)
    (logic-error "~a: model: expected a forest-model, got ~e" who model))
  (live-anchor/who who model 'forest))

(define/who (forest-model->bytes who model #:resources [resources (current-device-resources)])
  (define anchor (forest-anchor/who who model))
  (with-host-bytes #:who who ([held 0])
    (cuml-ensemble-forest-dump-job who resources anchor (host-bytes->uint64 held))
    (host-bytes->bytes/who who held)))

(define-codes output-code [value 0] [per-tree 1] [leaf-ids 2])

;; The model's anchor, for a job that asks it about X.
(define/who (forest-query who model X)
  (define anchor (forest-anchor/who who model))
  (define wanted (forest-model-dtype model))
  (unless (and (device-matrix? X) (eq? (dtype X) wanted))
    (logic-error "~a: X: expected a device-matrix of ~a, got ~e" who wanted X))
  anchor)

(define/who (forest-output who model X output resources)
  (define anchor (forest-query/who who model X))
  (define out (deposit-for/who who resources))
  (cuml-ensemble-forest-predict-job who resources anchor X out (output-code output))
  (match-define (list answers) (deposit->list out))
  answers)

(define/who (forest-model-predict who model X #:resources [resources (current-device-resources)])
  (forest-output/who who model X 'value resources))

(define/who (forest-model-predict-per-tree who
                                           model
                                           X
                                           #:resources [resources (current-device-resources)])
  (forest-output/who who model X 'per-tree resources))

(define/who (forest-model-leaf-ids who model X #:resources [resources (current-device-resources)])
  (forest-output/who who model X 'leaf-ids resources))
