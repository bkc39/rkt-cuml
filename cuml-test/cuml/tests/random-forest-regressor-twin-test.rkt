#lang racket/base

(require (only-in cuml random-forest-regressor-model)
         (only-in cuml/ensemble random-forest-regressor-params)
         (only-in cuml/estimator predict)
         (only-in racket/list first)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-false check-true)
         (only-in raft device-vector->list)
         (only-in threading ~>)
         (only-in "private/common-data.rkt" unit-roundoff)
         (only-in "private/linear-data.rkt" dtypes on-matrix)
         (only-in "private/python-env.rkt" test-twin)
         (only-in "private/random-forest-data.rkt" result->host-forest)
         (only-in "private/random-forest-laws.rkt" exhaustive)
         (only-in "private/random-forest-referee.rkt" split-rows tree-visits)
         (only-in "private/random-forest-regression-data.rkt" distinct-regression regression-features)
         (only-in "private/random-forest-regression-referee.rkt" bounded make-training split-gain)
         (only-in "private/random-forest-regression-twin-data.rkt" fitted regression->fixture)
         (only-in "private/random-forest-twin-data.rkt"
                  check-python-twins
                  fixture
                  forest-params
                  sklearn-answers
                  trial))

(test-twin "the hyperparameters are Python cuML's, with seed 0 for its None"
  (define theirs (forest-params '(max-leaves oob-score) #:op "regressor-params"))
  (check-false (hash-ref theirs 'random-state))
  (check-equal? (hash-set theirs 'random-state 0) (random-forest-regressor-params)))

(define random-state (random 4294967087))

(define distinct
  (for/list ([seed (in-list '(0 1 2))])
    (define p (distinct-regression 100 seed))
    (regression->fixture (string->symbol (format "distinct~a" seed)) p (regression-features p))))

(define trials
  (for*/list ([f (in-list distinct)]
              [criterion (in-list '(mse poisson))])
    (trial f (hash-set* exhaustive 'split-criterion criterion 'random-state random-state) #f)))

(define (check-against-sklearn dt t theirs)
  (match-define (trial (fixture _ features targets _ _) options _) t)
  (define rf (fitted dt t))
  (define wanted (map exact->inexact targets))
  (check-equal? (hash-ref theirs 'predict) wanted)
  (check-equal? (device-vector->list (predict rf (on-matrix features dt))) wanted)
  (define learnt (make-training features targets #f))
  (define (gain v)
    (split-gain (hash-ref options 'split-criterion)
                learnt
                v
                #:unit (inexact->exact (unit-roundoff dt))
                #:sums 0))
  (define visits (~> rf random-forest-regressor-model result->host-forest (tree-visits features)))
  (for ([tree (in-list visits)]
        [feature (in-list (hash-ref theirs 'features))]
        [threshold (in-list (hash-ref theirs 'thresholds))])
    (match-define (bounded ours error) (gain (first tree)))
    (match-define (bounded sklearns _) (gain (split-rows features feature threshold)))
    (check-true (<= (abs (- ours sklearns)) error)
                (format "~e, not ~e" (exact->inexact ours) (exact->inexact sklearns)))))

(test-twin "scikit-learn's trees and ours learn the training targets, and gain as much at the root"
  (for ([dt (in-list dtypes)])
    (check-python-twins dt
                        trials
                        (sklearn-answers dt trials #:op "sklearn-regress")
                        #:check check-against-sklearn)))
