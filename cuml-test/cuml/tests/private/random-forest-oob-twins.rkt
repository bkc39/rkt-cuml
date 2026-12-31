#lang racket/base

(require (only-in cuml random-forest-classifier-model random-forest-regressor-model)
         (only-in racket/list append*)
         (only-in racket/match match-define struct*)
         (only-in racket/math nan?)
         (only-in rackunit check-equal? check-true)
         (only-in "python-env.rkt" floats->bits test-twin)
         (only-in "random-forest-data.rkt" real-weights)
         (only-in "random-forest-oob-laws.rkt" oob-of)
         (only-in "random-forest-regression-data.rkt" criteria)
         (prefix-in
          regressor:
          (only-in "random-forest-regression-twin-data.rkt" check-python fitted python-answers))
         (only-in "random-forest-regression-twin-data.rkt" score-bound synthetic trial-of)
         (only-in "random-forest-twin-data.rkt"
                  check-python
                  check-python-twins
                  fitted
                  fixture
                  fixtures
                  options-of
                  python-answers
                  rows
                  trial))

(provide test-classifier-oob-twins
         test-regressor-oob-twins)

;; Options and weights.
(define settings
  (for*/list ([more (in-list '(() (max-samples 0.4) (n-estimators 25 max-depth 3)))]
              [weights (in-list (list #f (real-weights rows)))])
    (list (list* 'oob-score #t more) weights)))

;; Python's row that every tree drew holds 0s.
(define (check-answers answers theirs)
  (define pythons
    (for/list ([v (in-list answers)])
      (if (nan? v) 0.0 v)))
  (check-equal? (floats->bits 'float64 pythons) (hash-ref theirs 'oob_bits)))

;; check takes the trial, its model and Python's, and gives the answers.
(define (check-trials dt trials all-theirs check-forest fitted model-of check)
  (define some-row-in-every-tree? #f)
  (define (check-trial own-dt t theirs)
    (check-forest own-dt t theirs)
    (define-values (score means) (oob-of (model-of (fitted own-dt t))))
    (define answers (append* means))
    (check-answers answers theirs)
    (check t score answers (hash-ref theirs 'oob_score))
    (when (ormap nan? answers)
      (set! some-row-in-every-tree? #t)))
  (check-python-twins dt trials all-theirs #:check check-trial)
  (check-true some-row-in-every-tree?))

(define (test-classifier-oob-twins dt)
  (define trials
    (for*/list ([f (in-list fixtures)]
                [setting (in-list settings)])
      (match-define (list more weights) setting)
      (trial f (options-of more) weights)))
  (test-twin (format "out-of-bag class shares and their score are Python's, ~a" dt)
    (check-trials dt
                  trials
                  (python-answers dt trials)
                  check-python
                  fitted
                  random-forest-classifier-model
                  (lambda (_ ours _answers theirs) (check-equal? ours theirs)))))

(define ((check-r2 dt) t ours answers theirs)
  (match-define (trial (struct* fixture ([labels targets])) _ _) t)
  (define counted
    (for/list ([y (in-list targets)]
               [v (in-list answers)]
               #:unless (nan? v))
      y))
  (check-true (<= (abs (- ours theirs)) (score-bound counted ours dt))
              (format "~a, not ~a" ours theirs)))

(define (test-regressor-oob-twins dt)
  (define trials
    (for*/list ([criterion (in-list criteria)]
                [setting (in-list settings)])
      (match-define (list more weights) setting)
      (trial-of synthetic criterion more weights)))
  (test-twin (format "out-of-bag predictions are Python's, and so is their score, ~a" dt)
    (check-trials dt
                  trials
                  (regressor:python-answers dt trials)
                  regressor:check-python
                  regressor:fitted
                  random-forest-regressor-model
                  (check-r2 dt))))
