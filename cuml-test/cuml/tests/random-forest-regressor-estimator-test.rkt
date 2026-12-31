#lang racket/base

(require (only-in cuml
                  native-model-released?
                  random-forest-regressor
                  random-forest-regressor-model
                  random-forest-regressor?
                  with-native-models)
         (only-in cuml/ensemble
                  random-forest-regressor-fit
                  random-forest-regressor-params
                  random-forest-regressor-predict
                  random-forest-regressor-result-forest
                  random-forest-regressor-result-oob-prediction
                  random-forest-regressor-result-oob-score)
         (only-in cuml/estimator
                  classifier?
                  estimator-params
                  estimator-set-params
                  fit
                  fitted?
                  predict
                  predict-proba
                  predictor?
                  score
                  scorer?)
         (only-in cuml/metrics r2-score)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-exn check-false check-not-equal? check-true test-case)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in threading ~>)
         (only-in "private/common-data.rkt" host on-vector)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/estimator-data.rkt" printed round-trips)
         (only-in "private/linear-data.rkt" dtypes on-matrix)
         (only-in "private/random-forest-data.rkt" dyadic-weights grown-of)
         (only-in "private/random-forest-regression-data.rkt" grid-regression regression))

(define changed
  (hasheq 'n-estimators 7
          'split-criterion 'poisson
          'max-depth 3
          'max-leaf-nodes 5
          'max-features 2
          'n-bins 16
          'min-samples-leaf 4
          'min-samples-split 0.25
          'min-impurity-decrease 0.125
          'bootstrap #f
          'max-samples 0.5
          'oob-score #t
          'random-state 9
          'n-streams 2
          'max-batch-size 8))

(test-case "every parameter round-trips and prints"
  (check-equal? (estimator-params (random-forest-regressor)) (random-forest-regressor-params))
  (check-equal? (round-trips random-forest-regressor changed) changed)
  (define rf (random-forest-regressor #:n-estimators 7 #:max-features 1/3))
  (check-true (random-forest-regressor? rf))
  (check-false (fitted? rf))
  (check-false (random-forest-regressor-model rf))
  (check-equal? (map (lambda (capable?) (capable? rf)) (list predictor? scorer? classifier?))
                '(#t #t #f))
  (check-equal? (estimator-params (estimator-set-params rf changed)) changed)
  (check-equal? (printed (random-forest-regressor #:n-estimators 7))
                (for/list ([_ (in-range 3)])
                  "#<random-forest-regressor #:n-estimators 7>")))

(define n 150)
(match-define (regression features targets) (grid-regression n 5))

(test-gpu "fit, predict and score equal the procedures"
  (for ([dt (in-list dtypes)])
    (test-case (format "~a" dt)
      (define X (on-matrix features dt))
      (define y (on-vector targets dt))
      (define w (on-vector (dyadic-weights n 6) dt))
      (define rf
        (fit (random-forest-regressor #:n-estimators 5 #:max-depth 3 #:random-state 3)
             X
             y
             #:sample-weight w))
      (define r
        (random-forest-regressor-fit X
                                     y
                                     #:n-estimators 5
                                     #:max-depth 3
                                     #:random-state 3
                                     #:sample-weight w))
      (define guesses (random-forest-regressor-predict r X))
      (check-equal? (grown-of (random-forest-regressor-model rf)) (grown-of r))
      (check-equal? (host (predict rf X)) (host guesses))
      (define plain (score rf X y))
      (check-equal? plain (r2-score y guesses))
      (check-true (< 1/3 plain 1))
      (check-equal? (score rf X y #:sample-weight w) (r2-score y guesses #:sample-weight w))
      (check-not-equal? (score rf X y #:sample-weight w) plain))))

(test-gpu "a fit without out-of-bag results has no such score or prediction"
  (define r (random-forest-regressor-fit (on-matrix features) (on-vector targets) #:n-estimators 1))
  (check-false (random-forest-regressor-result-oob-score r))
  (check-false (random-forest-regressor-result-oob-prediction r)))

(test-gpu "the settings reach the fit"
  (define X (on-matrix features 'float32))
  (define y (on-vector targets 'float32))
  (define (grown . options)
    (~> (apply hash-set* (hasheq 'n-estimators 4) options)
        (estimator-set-params (random-forest-regressor) _)
        (fit X y)
        random-forest-regressor-model
        grown-of))
  (check-equal? (grown) (grown-of (random-forest-regressor-fit X y #:n-estimators 4)))
  (check-not-equal? (grown) (grown 'split-criterion 'inverse-gaussian))
  (check-not-equal? (grown) (grown 'random-state 1)))

(test-gpu "a released forest ends its estimator's predictions, and a new fit starts again"
  (define X (on-matrix features 'float32))
  (define y (on-vector targets 'float32))
  (define rf (fit (random-forest-regressor #:n-estimators 3) X y))
  (define refit (fit rf X y))
  (define forest (random-forest-regressor-result-forest (random-forest-regressor-model rf)))
  (define guesses (host (predict rf X)))
  (check-equal? (with-native-models ([_ forest]) (host (predict rf X))) guesses)
  (check-true (native-model-released? forest))
  (check-cuml-error 'logic
                    "predict: model: expected a live model, got a released one"
                    (lambda () (predict rf X)))
  (check-cuml-error 'logic
                    "score: model: expected a live model, got a released one"
                    (lambda () (score rf X y)))
  (check-true (fitted? rf))
  (check-equal? (host (predict refit X)) guesses)
  (check-equal? (host (predict (fit rf X y) X)) guesses))

(test-gpu "refusals name the generic"
  (define X (on-matrix features 'float32))
  (define y (on-vector targets 'float32))
  (check-cuml-error 'logic
                    "fit: random-forest-regressor needs y"
                    (lambda () (fit (random-forest-regressor) X)))
  (check-cuml-error 'logic
                    "predict: random-forest-regressor is not fitted"
                    (lambda () (predict (random-forest-regressor) X)))
  (check-cuml-error
   'logic
   "fit: split-criterion: expected 'mse, 'poisson, 'gamma or 'inverse-gaussian, got 'gini"
   (lambda () (fit (random-forest-regressor #:split-criterion 'gini) X y)))
  (define rf (fit (random-forest-regressor #:n-estimators 1) X y))
  (check-exn #rx"expected: classifier[?]" (lambda () (predict-proba rf X))))
