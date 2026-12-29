#lang racket/base

(require (only-in cuml
                  accuracy-score
                  native-model-released?
                  random-forest-classifier
                  random-forest-classifier-model
                  random-forest-classifier?
                  with-native-models)
         (only-in cuml/ensemble
                  random-forest-classifier-fit
                  random-forest-classifier-params
                  random-forest-classifier-predict
                  random-forest-classifier-predict-log-proba
                  random-forest-classifier-predict-proba
                  random-forest-classifier-result-forest)
         (only-in cuml/estimator
                  classifier?
                  decision-function
                  estimator-params
                  estimator-set-params
                  fit
                  fitted?
                  predict
                  predict-log-proba
                  predict-proba
                  predictor?
                  score
                  scorer?)
         (only-in racket/generic exn:fail:support?)
         (only-in racket/list count)
         (only-in rackunit check-equal? check-exn check-false check-not-equal? check-true test-case)
         (only-in raft device-matrix->list*)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in threading ~>)
         (only-in "private/common-data.rkt" host on-vector)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/estimator-data.rkt" printed round-trips)
         (only-in "private/linear-data.rkt" dtypes on-matrix)
         (only-in "private/random-forest-data.rkt"
                  dyadic-weights
                  grid-problem
                  grown-of
                  problem-codes
                  problem-features))

(define changed
  (hasheq 'n-estimators 7
          'split-criterion 'entropy
          'max-depth 3
          'max-leaf-nodes 5
          'max-features 2
          'n-bins 16
          'min-samples-leaf 4
          'min-samples-split 0.25
          'min-impurity-decrease 0.125
          'bootstrap #f
          'max-samples 0.5
          'class-weight 'balanced
          'random-state 9
          'n-streams 2
          'max-batch-size 8))

(test-case "every parameter round-trips and prints"
  (check-equal? (estimator-params (random-forest-classifier)) (random-forest-classifier-params))
  (check-equal? (round-trips random-forest-classifier changed) changed)
  (define rf (random-forest-classifier #:n-estimators 7 #:max-features #f))
  (check-true (random-forest-classifier? rf))
  (check-false (fitted? rf))
  (check-false (random-forest-classifier-model rf))
  (check-equal? (map (lambda (capable?) (capable? rf)) (list predictor? classifier? scorer?))
                '(#t #t #t))
  (check-equal? (estimator-params (estimator-set-params rf changed)) changed)
  (check-equal? (printed (random-forest-classifier #:n-estimators 7))
                (for/list ([_ (in-range 3)])
                  "#<random-forest-classifier #:n-estimators 7>")))

(define n 150)
(define p (grid-problem n 3 5))
(define symbols
  (for/list ([c (in-list (problem-codes p))])
    (vector-ref #(low mid high) c)))
(define heavy (hash 'low 2.0 'high 0.5))

(test-gpu "fit, the predictions and score equal the procedures"
  (for* ([dt (in-list dtypes)]
         [labels (in-list (list symbols (on-vector (problem-codes p) 'int32)))])
    (test-case (format "~a, ~a" dt (if (list? labels) 'list 'device))
      (define X (on-matrix (problem-features p) dt))
      (define w (on-vector (dyadic-weights n 6) dt))
      (define rf
        (fit (random-forest-classifier #:n-estimators 5 #:max-depth 2 #:random-state 3)
             X
             labels
             #:sample-weight w))
      (define r
        (random-forest-classifier-fit X
                                      labels
                                      #:n-estimators 5
                                      #:max-depth 2
                                      #:random-state 3
                                      #:sample-weight w))
      (define guesses (host (random-forest-classifier-predict r X)))
      (define hits
        (for/list ([guess (in-list guesses)]
                   [label (in-list (host labels))])
          (if (equal? guess label) 1.0 0.0)))
      (check-equal? (grown-of (random-forest-classifier-model rf)) (grown-of r))
      (check-equal? (host (predict rf X)) guesses)
      (check-equal? (device-matrix->list* (predict-proba rf X))
                    (device-matrix->list* (random-forest-classifier-predict-proba r X)))
      (check-equal? (device-matrix->list* (predict-log-proba rf X))
                    (device-matrix->list* (random-forest-classifier-predict-log-proba r X)))
      (define plain (score rf X labels))
      (check-equal? plain (~> (count (lambda (hit) (= hit 1.0)) hits) (/ n) exact->inexact))
      (check-true (< 1/3 plain 1))
      (check-equal? (score rf X labels #:sample-weight w)
                    (accuracy-score (on-vector (map (lambda (_) 1) hits) 'int32)
                                    (on-vector (map inexact->exact hits) 'int32)
                                    #:sample-weight w))
      (check-not-equal? (score rf X labels #:sample-weight w) plain))))

(test-gpu "class weights and the other settings reach the fit"
  (define X (on-matrix (problem-features p) 'float32))
  (define (grown . options)
    (~> (apply hash-set* (hasheq 'n-estimators 4 'class-weight heavy) options)
        (estimator-set-params (random-forest-classifier) _)
        (fit X symbols)
        random-forest-classifier-model
        grown-of))
  (check-equal? (grown)
                (grown-of (random-forest-classifier-fit X
                                                        symbols
                                                        #:n-estimators 4
                                                        #:class-weight heavy)))
  (check-not-equal? (grown) (grown 'class-weight #f))
  (check-not-equal? (grown) (grown 'random-state 1)))

(test-gpu "a released forest ends its estimator's predictions, and a new fit starts again"
  (define X (on-matrix (problem-features p) 'float32))
  (define rf (fit (random-forest-classifier #:n-estimators 3) X symbols))
  (define refit (fit rf X symbols))
  (define forest (random-forest-classifier-result-forest (random-forest-classifier-model rf)))
  (define guesses (predict rf X))
  (check-equal? (with-native-models ([_ forest]) (predict rf X)) guesses)
  (check-true (native-model-released? forest))
  (for ([call (in-list (list predict predict-proba predict-log-proba))]
        [name (in-list '(predict predict-proba predict-log-proba))])
    (check-cuml-error 'logic
                      (format "~a: model: expected a live model, got a released one" name)
                      (lambda () (call rf X))))
  (check-cuml-error 'logic
                    "score: model: expected a live model, got a released one"
                    (lambda () (score rf X symbols)))
  (check-true (fitted? rf))
  (check-equal? (predict refit X) guesses)
  (check-equal? (predict (fit rf X symbols) X) guesses))

(test-gpu "refusals name the generic"
  (define X (on-matrix (problem-features p) 'float32))
  (check-cuml-error 'logic
                    "fit: random-forest-classifier needs y"
                    (lambda () (fit (random-forest-classifier) X)))
  (check-cuml-error 'logic
                    "predict-proba: random-forest-classifier is not fitted"
                    (lambda () (predict-proba (random-forest-classifier) X)))
  (check-cuml-error 'logic
                    "fit: split-criterion: expected 'gini or 'entropy, got 'mse"
                    (lambda () (fit (random-forest-classifier #:split-criterion 'mse) X symbols)))
  (define rf (fit (random-forest-classifier #:n-estimators 1) X symbols))
  (check-exn exn:fail:support? (lambda () (decision-function rf X))))
