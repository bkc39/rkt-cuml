#lang racket/base

(require (only-in cuml random-forest-regressor random-forest-regressor-model)
         (only-in cuml/estimator estimator-set-params fit predict score)
         (only-in racket/dict in-dict)
         (only-in racket/match match-define struct*)
         (only-in racket/math sqr)
         (only-in rackunit check-equal? check-true)
         (only-in raft device-vector->list)
         (only-in threading ~>)
         (only-in "common-data.rkt" on-vector unit-roundoff)
         (only-in "linear-data.rkt" on-matrix)
         (only-in "metrics-data.rkt" exact-r2 r2-bound r2-gap)
         (only-in "python-env.rkt" floats->bits test-twin)
         (only-in "random-forest-data.rkt" dyadic-weights grown grown-bytes grown-of real-weights)
         (only-in "random-forest-regression-data.rkt" criteria grid-regression regression)
         (only-in "random-forest-twin-data.rkt"
                  answers
                  bytes-in
                  check-own-forests
                  check-python-twins
                  doubled-rows
                  fixture
                  query-rows
                  rows
                  trial)
         (only-in "real-mbsgd-data.rkt" diabetes))

(provide fitted
         regression->fixture
         test-option-twins
         test-real-twins
         test-weighted-twins)

(define (regression->fixture name p query)
  (match-define (regression features targets) p)
  (fixture name features targets targets query))

(define (fitted dt t)
  (match-define (trial (struct* fixture ([features features] [labels targets])) options weights) t)
  (fit (estimator-set-params (random-forest-regressor) options)
       (on-matrix features dt)
       (on-vector targets dt)
       #:sample-weight (on-vector weights dt)))

;; Python takes the mean of float32 targets and the sums about it in float32.
(define (score-bound targets r2 dt)
  (define n (length targets))
  (define mean (/ (apply + targets) n))
  (define variance (/ (for/sum ([y (in-list targets)]) (sqr (- y mean))) n))
  (if (eq? dt 'float32)
      (* 2 (+ n 4) (unit-roundoff dt) (- 1 r2) (+ 1 (/ (sqr mean) variance)))
      (* 2 r2-bound (max 1 (- 1 r2)))))

(define (check-score rf X targets dt theirs)
  (define ours (score rf X (on-vector targets dt)))
  (check-true (<= (abs (- ours theirs)) (score-bound targets ours dt))
              (format "~a, not ~a" ours theirs))
  (check-true (<= (r2-gap ours (exact-r2 targets (device-vector->list (predict rf X)))) r2-bound)))

(define (check-python dt t theirs)
  (match-define (trial (fixture _ features targets _ query) _ _) t)
  (define rf (fitted dt t))
  (match-define (grown bytes importances) (grown-of (random-forest-regressor-model rf)))
  (check-true (equal? bytes (bytes-in theirs)) "the forests differ")
  (check-equal? (floats->bits dt importances) (hash-ref theirs 'importances_bits))
  (check-equal? (~> rf (predict (on-matrix query dt)) device-vector->list (floats->bits dt _))
                (hash-ref theirs 'predict_bits))
  (check-score rf (on-matrix features dt) targets dt (hash-ref theirs 'score)))

(define (python-answers dt trials)
  (answers "cuml-regress" dt trials))

(define (check-twins dt trials)
  (define all-theirs (python-answers dt trials))
  (check-python-twins dt trials all-theirs #:check check-python)
  all-theirs)

(define synthetic
  (let ()
    (match-define (regression features targets) (grid-regression rows 1))
    (match-define (regression query _) (grid-regression query-rows 101))
    (regression->fixture 'grid
                         (regression (doubled-rows features 1) targets)
                         (doubled-rows query 101))))

(define options
  '(() (max-depth 3)
       (max-leaf-nodes 6)
       (max-features sqrt)
       (max-features log2)
       (max-features 4)
       (max-features 0.7)
       (n-bins 5)
       (min-samples-leaf 4)
       (min-samples-leaf 0.07)
       (min-samples-split 11)
       (min-samples-split 0.19)
       (min-impurity-decrease 0.015625)
       (bootstrap #f)
       (max-samples 0.6)
       (random-state 1)
       (random-state 4294967295)))

(define (trial-of f criterion more [weights #f])
  (trial f (apply hash-set* (hasheq 'n-estimators 4 'split-criterion criterion) more) weights))

(define (test-option-twins dt)
  (test-twin (format "each option grows Python's forest, and one of its own, ~a" dt)
    (check-own-forests (check-twins dt
                                    (for*/list ([criterion (in-list criteria)]
                                                [more (in-list options)])
                                      (trial-of synthetic criterion more)))
                       (length options))))

(define weightings
  (list (cons (real-weights rows) '())
        (cons (real-weights rows) '(max-samples 0.6 max-leaf-nodes 9))
        (cons (dyadic-weights rows 6 #:zeros? #t) '(bootstrap #f))
        (cons (dyadic-weights rows 7) '(bootstrap #f max-features 3 min-samples-leaf 3))
        (cons #f '(max-batch-size 7 n-streams 1))))

(define (test-weighted-twins dt)
  (test-twin (format "weights, batches and streams grow Python's forest, ~a" dt)
    (check-twins dt
                 (for*/list ([criterion (in-list criteria)]
                             [(weights more) (in-dict weightings)])
                   (trial-of synthetic criterion more weights)))))

(define (test-real-twins dt)
  (test-twin (format "diabetes grows Python's forests, ~a" dt)
    (define-values (features targets) (diabetes))
    (define f (regression->fixture 'diabetes (regression features targets) features))
    (check-twins dt
                 (list* (trial f (hasheq) #f)
                        (for/list ([criterion (in-list criteria)])
                          (trial-of f criterion '(n-estimators 10 max-features 0.33)))))))
