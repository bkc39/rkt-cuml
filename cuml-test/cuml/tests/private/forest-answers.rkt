#lang racket/base

(require (only-in cuml with-native-models)
         (only-in cuml/ensemble
                  bytes->forest-model
                  forest-model-leaf-ids
                  forest-model-predict
                  forest-model-predict-per-tree)
         (only-in racket/match match match-define)
         (only-in raft current-device-resources device-matrix->list* list*->device-matrix)
         (only-in "forest-data.rkt" random-rows)
         (only-in "forest-referee.rkt" host-forest host-forest->bytes))

(provide (struct-out answers)
         answers-of
         forest-dtype
         forest-features
         model-matrix
         predicted)

(struct answers (values per-tree leaf-ids) #:prefab)

(define (forest-dtype f)
  (match-define (host-forest header _) f)
  (match (hash-ref header 'threshold-type)
    [2 'float32]
    [3 'float64]))

(define (forest-features f)
  (match-define (host-forest header _) f)
  (hash-ref header 'n-features))

(define (model-matrix f rows seed)
  (list*->device-matrix (random-rows rows (forest-features f) seed) #:dtype (forest-dtype f)))

(define (answers-of m X #:resources [resources (current-device-resources)])
  (define (listed predict)
    (device-matrix->list* (predict m X #:resources resources)))
  (answers (listed forest-model-predict)
           (listed forest-model-predict-per-tree)
           (listed forest-model-leaf-ids)))

(define (predicted f rows)
  (define X (list*->device-matrix rows #:dtype (forest-dtype f)))
  (with-native-models ([m (bytes->forest-model (host-forest->bytes f))]) (answers-of m X)))
