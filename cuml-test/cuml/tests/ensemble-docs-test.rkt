#lang racket/base

(require (only-in cuml
                  native-model-released?
                  random-forest-classifier
                  random-forest-classifier-model
                  random-forest-regressor
                  random-forest-regressor-model
                  with-native-models)
         (only-in cuml/ensemble
                  bytes->forest-model
                  forest-model->bytes
                  forest-model-dtype
                  forest-model-leaf-ids
                  forest-model-n-outputs
                  forest-model-n-trees
                  forest-model-predict
                  forest-model-predict-per-tree
                  random-forest-classifier-fit
                  random-forest-classifier-predict
                  random-forest-classifier-predict-log-proba
                  random-forest-classifier-predict-proba
                  random-forest-classifier-result-classes
                  random-forest-classifier-result-feature-importances
                  random-forest-classifier-result-forest
                  random-forest-classifier-result-oob-decision-function
                  random-forest-classifier-result-oob-score
                  random-forest-regressor-fit
                  random-forest-regressor-predict
                  random-forest-regressor-result-feature-importances
                  random-forest-regressor-result-forest
                  random-forest-regressor-result-oob-prediction
                  random-forest-regressor-result-oob-score)
         (only-in cuml/estimator fit fitted? predict score)
         (only-in racket/file file->bytes)
         (only-in rackunit check-equal? check-true check-within test-case)
         (only-in raft
                  device-matrix->list*
                  device-vector->list
                  list*->device-matrix
                  list->device-vector)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in threading ~>)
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

(test-gpu "the manual: fit a random forest classifier and predict its rows"
  (define Xt (list*->device-matrix '((0 0) (0 1) (1 0) (5 5) (5 6) (6 5)) #:dtype 'float32))
  (define yt '(low low low high high high))
  (define r (random-forest-classifier-fit Xt yt #:n-estimators 10 #:bootstrap #f))
  (check-equal? (format "~a" (random-forest-classifier-result-forest r))
                "#<forest-model float32 10 trees>")
  (check-cuml-error 'logic
                    (string-append "random-forest-classifier-fit: max-features: expected a whole "
                                   "number from 1 to the 2 columns of X, got 3")
                    (lambda () (random-forest-classifier-fit Xt yt #:max-features 3)))
  (define o (random-forest-classifier-fit Xt yt #:n-estimators 50 #:oob-score #t))
  (check-equal? (random-forest-classifier-result-oob-score o) 1.0)
  (check-equal? (device-matrix->list* (random-forest-classifier-result-oob-decision-function o))
                '((0.0 1.0) (0.0 1.0) (0.0 1.0) (1.0 0.0) (1.0 0.0) (1.0 0.0)))
  (check-equal? (random-forest-classifier-result-classes r) '(high low))
  (check-within (device-vector->list (random-forest-classifier-result-feature-importances r))
                '(0.4 0.6)
                1e-6)
  (check-equal? (random-forest-classifier-predict r Xt) yt)
  (define low '(0.0 1.0))
  (define high '(1.0 0.0))
  (check-equal? (device-matrix->list* (random-forest-classifier-predict-proba r Xt))
                (list low low low high high high))
  (define log-low '(-inf.0 0.0))
  (define log-high '(0.0 -inf.0))
  (check-equal? (device-matrix->list* (random-forest-classifier-predict-log-proba r Xt))
                (list log-low log-low log-low log-high log-high log-high)))

(test-gpu "the manual: score the estimator, release its forest and fit it again"
  (define Xt (list*->device-matrix '((0 0) (0 1) (1 0) (5 5) (5 6) (6 5)) #:dtype 'float32))
  (define yt '(low low low high high high))
  (define rf (fit (random-forest-classifier #:n-estimators 10 #:bootstrap #f) Xt yt))
  (check-equal? (format "~a" rf)
                "#<random-forest-classifier fitted #:n-estimators 10 #:bootstrap #f>")
  (check-equal? (score rf Xt yt) 1.0)
  (check-equal? (with-native-models
                 ([forest
                   (random-forest-classifier-result-forest (random-forest-classifier-model rf))])
                 (predict rf Xt))
                yt)
  (check-cuml-error 'logic
                    "predict: model: expected a live model, got a released one"
                    (lambda () (predict rf Xt)))
  (check-true (fitted? (fit rf Xt yt))))

(test-gpu "the manual: fit a random forest regressor and predict new rows"
  (define Xt (list*->device-matrix '((0 0) (0 1) (1 0) (5 5) (5 6) (6 5)) #:dtype 'float32))
  (define yr (list->device-vector '(1 1 2 7 8 9) #:dtype 'float32))
  (define g (random-forest-regressor-fit Xt yr #:n-estimators 10 #:bootstrap #f))
  (check-equal? (device-vector->list (random-forest-regressor-predict g Xt))
                '(1.0 1.0 2.0 7.0 8.0 9.0))
  (check-cuml-error 'logic
                    "random-forest-regressor-fit: y: 'gamma needs targets above 0, got 0 at row 0"
                    (lambda ()
                      (random-forest-regressor-fit Xt
                                                   (list->device-vector '(0 1 2 7 8 9)
                                                                        #:dtype 'float32)
                                                   #:split-criterion 'gamma)))
  (define o (random-forest-regressor-fit Xt yr #:n-estimators 50 #:oob-score #t))
  (check-within (random-forest-regressor-result-oob-score o) 0.8502963872367872 1e-12)
  (check-within (device-vector->list (random-forest-regressor-result-oob-prediction o))
                '(31/17 18/17 1 94/13 107/15 130/21)
                1e-12)
  (check-within (device-vector->list (random-forest-regressor-result-feature-importances g))
                '(0.03125 0.96875)
                1e-6)
  (define corners (list*->device-matrix '((0 0) (9 9)) #:dtype 'float32))
  (check-equal? (device-vector->list (random-forest-regressor-predict g corners)) '(1.0 9.0)))

(test-gpu "the manual: score the regressor and read its forest"
  (define Xt (list*->device-matrix '((0 0) (0 1) (1 0) (5 5) (5 6) (6 5)) #:dtype 'float32))
  (define yr (list->device-vector '(1 1 2 7 8 9) #:dtype 'float32))
  (define rfr (fit (random-forest-regressor #:n-estimators 10 #:bootstrap #f) Xt yr))
  (check-equal? (format "~a" rfr)
                "#<random-forest-regressor fitted #:n-estimators 10 #:bootstrap #f>")
  (check-equal? (score rfr Xt yr) 1.0)
  (check-equal?
   (~> rfr random-forest-regressor-model random-forest-regressor-result-forest (format "~a" _))
   "#<forest-model float32 10 trees>"))
