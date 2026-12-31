#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/deposit deposit-for/who)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in cuml/core/private/model
                  deposit->native-model/who
                  live-anchor/who
                  native-model
                  native-model-released?)
         (only-in raft current-device-resources)
         (only-in raft/unsafe code->dtype)
         (only-in "host-bytes.rkt"
                  host-bytes->bytes/who
                  host-bytes->uint64
                  host-bytes-fill!/who
                  with-host-bytes)
         (only-in "native.rkt"
                  cuml-ensemble-forest-dump-job
                  cuml-ensemble-forest-load-job
                  cuml-ensemble-model-release-job))

(provide bytes->forest-model
         bytes->forest-model/who
         forest-model->bytes
         forest-model->bytes/who
         forest-model-dtype
         forest-model-n-features
         forest-model-n-outputs
         forest-model-n-trees
         forest-model?)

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

(define/who (bytes->forest-model who bytes #:resources [resources (current-device-resources)])
  (unless (bytes? bytes)
    (logic-error "~a: bytes: expected a byte string, got ~e" who bytes))
  (define out (deposit-for/who who resources))
  (define-values (dtype-code _task n-trees n-features n-outputs _leaf-size opaque-bytes)
    (with-host-bytes #:who who ([held (bytes-length bytes)])
      (host-bytes-fill!/who who held bytes)
      (cuml-ensemble-forest-load-job who resources (host-bytes->uint64 held) out)))
  (define ((forest-model-of dtype) kind anchor release state phantom size)
    (forest-model kind anchor release state phantom size dtype n-trees n-features n-outputs))
  (define-values (model _regions)
    (deposit->native-model/who who
                               'forest
                               out
                               cuml-ensemble-model-release-job
                               #:opaque-bytes opaque-bytes
                               #:make (forest-model-of (code->dtype dtype-code))))
  model)

(define/who (forest-model->bytes who model #:resources [resources (current-device-resources)])
  (unless (forest-model? model)
    (logic-error "~a: model: expected a forest-model, got ~e" who model))
  (define anchor (live-anchor/who who model 'forest))
  (with-host-bytes #:who who ([held 0])
    (cuml-ensemble-forest-dump-job who resources anchor (host-bytes->uint64 held))
    (host-bytes->bytes/who who held)))
