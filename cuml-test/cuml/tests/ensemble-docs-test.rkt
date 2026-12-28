#lang racket/base

(require (only-in cuml native-model-released? with-native-models)
         (only-in cuml/ensemble
                  bytes->forest-model
                  forest-model->bytes
                  forest-model-dtype
                  forest-model-leaf-ids
                  forest-model-n-outputs
                  forest-model-n-trees
                  forest-model-predict
                  forest-model-predict-per-tree)
         (only-in racket/file file->bytes)
         (only-in rackunit check-equal? check-true check-within test-case)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/forest-data.rkt" documented-forest)
         (only-in "private/forest-referee.rkt" host-forest->bytes))

(define forest.tl (collection-file-path "forest.tl" "cuml" "scribblings" "reference" "data"))

(test-case "the manual: forest.tl is the documented forest"
  (check-equal? (file->bytes forest.tl) (host-forest->bytes (documented-forest))))

(test-gpu "the manual: load a forest, copy it and release the copy"
  (define m (bytes->forest-model (file->bytes forest.tl)))
  (check-equal? (format "~a" m) "#<forest-model float32 3 trees>")
  (check-cuml-error
   'logic
   "bytes->forest-model: bytes: ends at byte 200, inside tree 0; pass the whole model"
   (lambda () (bytes->forest-model (subbytes (file->bytes forest.tl) 0 200))))
  (define copy (bytes->forest-model (forest-model->bytes m)))
  (check-true (equal? (forest-model->bytes copy) (forest-model->bytes m)))
  (check-equal? (list (forest-model-dtype m) (forest-model-n-trees m) (forest-model-n-outputs m))
                '(float32 3 2))
  (check-equal? (with-native-models ([held copy]) (forest-model-n-trees held)) 3)
  (check-true (native-model-released? copy))
  (check-equal? (format "~a" copy) "#<forest-model float32 3 trees released>"))

(test-gpu "the manual: predict with a forest, tree by tree and by leaf"
  (define m (bytes->forest-model (file->bytes forest.tl)))
  (define X (list*->device-matrix '((0 0) (1 0) (+nan.0 3)) #:dtype 'float32))
  (check-within (device-matrix->list* (forest-model-predict m X))
                '((3/4 1/4) (7/12 5/12) (5/12 7/12))
                1e-7)
  (check-equal? (device-matrix->list* (forest-model-predict-per-tree m X))
                '((0.75 0.25 1.0 0.0 0.5 0.5) (0.25 0.75 1.0 0.0 0.5 0.5)
                                              (0.75 0.25 0.0 1.0 0.5 0.5)))
  (check-equal? (device-matrix->list* (forest-model-leaf-ids m X)) '((1 1 0) (2 1 0) (1 3 0))))
